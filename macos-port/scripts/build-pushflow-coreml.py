#!/usr/bin/env python3
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper
import onnxruntime as ort
import coremltools as ct
from coremltools.converters.mil import Builder as mb

sys.path.insert(0, "/Users/ramironehuensanabria/Desktop/PushFPS/PushFPS-git/scripts/pushflow")
import prepare_runtime as pr
import rife_graph

SCRATCH = Path("/Users/ramironehuensanabria/.gemini/antigravity/brain/bfffd061-141d-41ae-b445-8f501768f342/scratch/pushflow_work")
RAW_V2_ONNX = SCRATCH / "extracted/rife_v2/rife_v4.25_lite.onnx"
COREMLC = "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/coremlcompiler"


def get_attrs(node):
    out = {}
    for a in node.attribute:
        if a.type == onnx.AttributeProto.INT:
            out[a.name] = int(a.i)
        elif a.type == onnx.AttributeProto.FLOAT:
            out[a.name] = float(a.f)
        elif a.type == onnx.AttributeProto.INTS:
            out[a.name] = [int(x) for x in a.ints]
        elif a.type == onnx.AttributeProto.STRING:
            out[a.name] = a.s.decode("utf-8")
        elif a.type == onnx.AttributeProto.TENSOR:
            out[a.name] = numpy_helper.to_array(a.t)
    return out


def prepare_folded_onnx(pad_h: int, pad_w: int) -> Path:
    m = onnx.load(str(RAW_V2_ONNX))
    exp, _ = rife_graph.expose(m, batched=True)
    for idx, val in enumerate([1, 7, pad_h, pad_w]):
        d = exp.graph.input[0].type.tensor_type.shape.dim[idx]
        d.ClearField("dim_param")
        d.dim_value = val
    fixed_path = SCRATCH / f"rife_v2_fixed_{pad_w}x{pad_h}.onnx"
    folded_path = SCRATCH / f"rife_v2_folded_{pad_w}x{pad_h}.onnx"
    onnx.save(exp, str(fixed_path))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = str(folded_path)
    ort.InferenceSession(str(fixed_path), so, providers=["CPUExecutionProvider"])
    return folded_path


def build_pushflow_mlpackage(pad_h: int, pad_w: int, folded_onnx: Path, out_pkg: Path):
    model = onnx.load(str(folded_onnx))
    graph = model.graph
    inits = {i.name: numpy_helper.to_array(i).copy() for i in graph.initializer}

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, 6, pad_h, pad_w)),
            mb.TensorSpec(shape=(1, 1, 1, 1)),
        ],
        opset_version=ct.target.macOS14,
    )
    def prog(frames, timestep):
        ones_hw = mb.const(val=np.ones((1, 1, pad_h, pad_w), dtype=np.float32))
        t_plane = mb.mul(x=ones_hw, y=timestep)
        inp7 = mb.concat(values=[frames, t_plane], axis=1)

        env = {graph.input[0].name: inp7}
        np_env = dict(inits)

        def get_var(name):
            if name in env:
                return env[name]
            arr = inits[name]
            if arr.dtype == np.int64:
                arr = arr.astype(np.int32)
            v = mb.const(val=arr)
            env[name] = v
            return v

        for idx, node in enumerate(graph.node):
            op = node.op_type
            attrs = get_attrs(node)
            ins = list(node.input)
            outs = list(node.output)

            if op == "Constant":
                val = attrs["value"]
                if val.dtype == np.int64:
                    val = val.astype(np.int32)
                np_env[outs[0]] = val
                env[outs[0]] = mb.const(val=val)
            elif op == "Identity":
                env[outs[0]] = get_var(ins[0])
                if ins[0] in np_env:
                    np_env[outs[0]] = np_env[ins[0]]
            elif op == "Pad":
                pads_arr = np_env[ins[1]].astype(np.int32).tolist()
                if all(p == 0 for p in pads_arr):
                    env[outs[0]] = get_var(ins[0])
                else:
                    # ONNX pads: [x0_begin, x1_begin, x2_begin, x3_begin, x0_end, x1_end, x2_end, x3_end]
                    rank = len(pads_arr) // 2
                    mil_pad = []
                    for r in range(rank):
                        mil_pad.extend([pads_arr[r], pads_arr[r + rank]])
                    mode = attrs.get("mode", "constant")
                    env[outs[0]] = mb.pad(x=get_var(ins[0]), pad=mil_pad, mode=mode)
            elif op == "Conv":
                x = get_var(ins[0])
                w = inits[ins[1]].astype(np.float32)
                strides = attrs.get("strides", [1, 1])
                pads = attrs.get("pads", [0, 0, 0, 0])
                mil_pad = [pads[0], pads[2], pads[1], pads[3]]
                dilations = attrs.get("dilations", [1, 1])
                groups = attrs.get("group", 1)
                kwargs = dict(x=x, weight=w, strides=strides, pad_type="custom", pad=mil_pad, dilations=dilations, groups=groups)
                if len(ins) > 2 and ins[2]:
                    kwargs["bias"] = inits[ins[2]].astype(np.float32)
                env[outs[0]] = mb.conv(**kwargs)
            elif op == "ConvTranspose":
                x = get_var(ins[0])
                w = inits[ins[1]].astype(np.float32)
                strides = attrs.get("strides", [1, 1])
                pads = attrs.get("pads", [0, 0, 0, 0])
                mil_pad = [pads[0], pads[2], pads[1], pads[3]]
                dilations = attrs.get("dilations", [1, 1])
                groups = attrs.get("group", 1)
                kwargs = dict(x=x, weight=w, strides=strides, pad_type="custom", pad=mil_pad, dilations=dilations, groups=groups)
                if len(ins) > 2 and ins[2]:
                    kwargs["bias"] = inits[ins[2]].astype(np.float32)
                env[outs[0]] = mb.conv_transpose(**kwargs)
            elif op == "LeakyRelu":
                env[outs[0]] = mb.leaky_relu(x=get_var(ins[0]), alpha=float(attrs.get("alpha", 0.2)))
            elif op == "Sigmoid":
                env[outs[0]] = mb.sigmoid(x=get_var(ins[0]))
            elif op == "Add":
                env[outs[0]] = mb.add(x=get_var(ins[0]), y=get_var(ins[1]))
            elif op == "Sub":
                env[outs[0]] = mb.sub(x=get_var(ins[0]), y=get_var(ins[1]))
            elif op == "Mul":
                env[outs[0]] = mb.mul(x=get_var(ins[0]), y=get_var(ins[1]))
            elif op == "Concat":
                axis = int(attrs.get("axis", 1))
                env[outs[0]] = mb.concat(values=[get_var(i) for i in ins], axis=axis)
            elif op == "DepthToSpace":
                bs = int(attrs.get("blocksize", 2))
                x = get_var(ins[0])
                n_b, c_in, h_in, w_in = x.shape
                c_out = c_in // (bs * bs)
                r1 = mb.reshape(x=x, shape=[n_b, c_out, bs, bs, h_in, w_in])
                t1 = mb.transpose(x=r1, perm=[0, 1, 4, 2, 5, 3])
                env[outs[0]] = mb.reshape(x=t1, shape=[n_b, c_out, h_in * bs, w_in * bs])
            elif op == "Transpose":
                perm = attrs["perm"]
                env[outs[0]] = mb.transpose(x=get_var(ins[0]), perm=perm)
            elif op == "Reshape":
                x = get_var(ins[0])
                raw_shape = np_env[ins[1]].astype(np.int32).tolist()
                allowzero = int(attrs.get("allowzero", 0))
                resolved = []
                for idx_s, s in enumerate(raw_shape):
                    if s == 0 and allowzero == 0 and idx_s < len(x.shape):
                        resolved.append(int(x.shape[idx_s]))
                    else:
                        resolved.append(int(s))
                env[outs[0]] = mb.reshape(x=x, shape=resolved)
            elif op == "Split":
                axis = int(attrs.get("axis", 1))
                x = get_var(ins[0])
                if len(ins) > 1 and ins[1] in np_env:
                    split_sizes = np_env[ins[1]].astype(np.int32).tolist()
                    res = mb.split(x=x, split_sizes=split_sizes, axis=axis)
                else:
                    res = mb.split(x=x, num_splits=len(outs), axis=axis)
                if len(outs) == 1:
                    env[outs[0]] = res
                else:
                    for o_name, r_var in zip(outs, res):
                        env[o_name] = r_var
            elif op == "Slice":
                x = get_var(ins[0])
                starts = np_env[ins[1]].astype(np.int32).tolist()
                ends = np_env[ins[2]].astype(np.int32).tolist()
                axes = np_env[ins[3]].astype(np.int32).tolist()
                rank = len(x.shape)
                begin = [0] * rank
                end = list(x.shape)
                for st, en, ax in zip(starts, ends, axes):
                    if ax < 0:
                        ax += rank
                    begin[ax] = st
                    end[ax] = min(en, x.shape[ax])
                env[outs[0]] = mb.slice_by_index(x=x, begin=begin, end=end)
            elif op == "Resize":
                x = get_var(ins[0])
                scales = np_env[ins[2]].astype(np.float32).tolist() if (len(ins) > 2 and ins[2] in np_env and np_env[ins[2]].size > 0) else None
                if scales is not None:
                    th = int(round(float(x.shape[2]) * float(scales[2])))
                    tw = int(round(float(x.shape[3]) * float(scales[3])))
                else:
                    sizes = np_env[ins[3]].astype(np.int32).tolist()
                    th, tw = int(sizes[2]), int(sizes[3])
                env[outs[0]] = mb.resize_bilinear(
                    x=x,
                    target_size_height=th,
                    target_size_width=tw,
                    sampling_mode="UNALIGN_CORNERS",
                )
            elif op == "GridSample":
                x = get_var(ins[0])
                grid = get_var(ins[1])
                env[outs[0]] = mb.resample(
                    x=x,
                    coordinates=grid,
                    sampling_mode="bilinear",
                    padding_mode="border",
                    padding_value=0.0,
                    coordinates_mode="normalized_minus_one_to_one",
                    align_corners=bool(attrs.get("align_corners", 1) != 0),
                )
            else:
                raise RuntimeError(f"Unsupported op {op}")

        g0 = env["pushflow_grid0"]
        g1 = env["pushflow_grid1"]
        mk = env["pushflow_mask"]
        if len(g0.shape) == 4 and g0.shape[-1] == 2:
            g0 = mb.transpose(x=g0, perm=[0, 3, 1, 2])
        if len(g1.shape) == 4 and g1.shape[-1] == 2:
            g1 = mb.transpose(x=g1, perm=[0, 3, 1, 2])
        return mb.concat(values=[g0, g1, mk], axis=1, name="pushflow_fields")

    mlmodel = ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
    )
    mlmodel.save(str(out_pkg))
    return mlmodel


def check_and_compile(pad_h: int, pad_w: int, out_name: str):
    folded = prepare_folded_onnx(pad_h, pad_w)
    pkg = SCRATCH / f"{out_name}.mlpackage"
    build_pushflow_mlpackage(pad_h, pad_w, folded, pkg)

    f0 = pr.frame(pad_w, pad_h, 160)
    f1 = pr.frame(pad_w, pad_h, 184)
    f_mid = pr.frame(pad_w, pad_h, 172)
    t_val = np.array([[[[0.5]]]], dtype=np.float32)

    sess = ort.InferenceSession(str(folded), providers=["CPUExecutionProvider"])
    ort_rgb = sess.run(None, {"input": pr.tensor(f0, f1, 0.5, 7)})[0][0]

    cm = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)
    for _ in range(4):
        cm.predict({"frames": np.concatenate([f0, f1], axis=0)[None], "timestep": t_val})

    same_out = cm.predict({"frames": np.concatenate([f0, f0], axis=0)[None], "timestep": t_val})["pushflow_fields"]
    mov_out = cm.predict({"frames": np.concatenate([f0, f1], axis=0)[None], "timestep": t_val})["pushflow_fields"]

    def recon(a, b, fields):
        g0 = np.moveaxis(fields[0, 0:2], 0, -1)[None]
        g1 = np.moveaxis(fields[0, 2:4], 0, -1)[None]
        mk = fields[:, 4:5]
        return pr.rebuild_scaled(a, b, g0, g1, mk, align=1, mask_for_first=True, model_hw=(pad_h, pad_w))

    rec_same = recon(f0, f0, same_out)
    rec_mov = recon(f0, f1, mov_out)
    blend = 0.5 * (f0 + f1)

    times = []
    inp_mov = np.concatenate([f0, f1], axis=0)[None]
    for _ in range(30):
        t0 = time.perf_counter()
        cm.predict({"frames": inp_mov, "timestep": t_val})
        times.append((time.perf_counter() - t0) * 1000.0)

    print(
        f"[{out_name} {pad_w}x{pad_h} M4 Neural Engine] "
        f"p50={np.median(times):.2f}ms p95={np.percentile(times, 95):.2f}ms | "
        f"vs_ORT={pr.psnr(rec_mov, ort_rgb):.2f}dB identical={pr.psnr(rec_same, f0):.2f}dB "
        f"moving={pr.psnr(rec_mov, f_mid):.2f}dB (plain_blend={pr.psnr(blend, f_mid):.2f}dB)"
    )

    subprocess.run([COREMLC, "compile", str(pkg), str(SCRATCH)], check=True)
    print("Compiled:", SCRATCH / f"{out_name}.mlmodelc")


if __name__ == "__main__":
    check_and_compile(256, 512, "PushFlowRifeLite")
    check_and_compile(384, 640, "PushFlowRifeBalanced")
