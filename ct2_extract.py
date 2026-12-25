import os, re, glob, json, math, struct, shutil, argparse
import numpy as np
import torch
from safetensors.torch import save_file

DTYPES = {0: np.float32, 1: np.int8, 2: np.int16, 3: np.int32, 4: np.float16, 5: None}

def ensure_model_bin():
    bin_path = "ct2_int8/model.bin"
    parts_dir = "ct2_int8/parts"
    if not os.path.exists(bin_path) and os.path.isdir(parts_dir):
        parts = sorted(glob.glob(os.path.join(parts_dir, "model.bin.part-*")))
        if parts:
            with open(bin_path, "wb") as out:
                for p in parts:
                    with open(p, "rb") as f:
                        shutil.copyfileobj(f, out)
    return bin_path

def read_ct2_model(path):
    with open(path, "rb") as f:
        buf = f.read()
    off = 0
    def u32():
        nonlocal off
        v = struct.unpack_from("<I", buf, off)[0]; off += 4; return v
    def u16():
        nonlocal off
        v = struct.unpack_from("<H", buf, off)[0]; off += 2; return v
    def u8():
        nonlocal off
        v = buf[off]; off += 1; return v
    def s():
        nonlocal off
        n = u16()
        v = buf[off:off+n-1].decode("utf-8")
        off += n
        return v

    version = u32(); spec = s(); revision = u32(); nvars = u32()
    vars_dict = {}
    for _ in range(nvars):
        name = s(); rank = u8()
        shape = tuple(u32() for _ in range(rank))
        dtype_id = u8(); nbytes = u32()
        if dtype_id == 5:
            raw = np.frombuffer(buf, dtype=np.uint16, count=nbytes//2, offset=off)
            arr = (raw.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        else:
            dt = DTYPES.get(dtype_id, np.float32)
            arr = np.frombuffer(buf, dtype=dt, count=nbytes//np.dtype(dt).itemsize, offset=off).reshape(shape)
        off += nbytes
        vars_dict[name] = arr

    aliases = {}
    if off + 4 <= len(buf):
        naliases = u32()
        for _ in range(naliases):
            a = s(); t = s(); aliases[a] = t
    for a, t in aliases.items():
        if a not in vars_dict and t in vars_dict:
            vars_dict[a] = vars_dict[t]
    return version, spec, vars_dict

def sanitize(arr):
    arr = np.asarray(arr, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, -60000.0, 60000.0)

def dequantize(name, variables):
    w = variables[name]
    scale = None
    for cand in [
        name + "_scale",
        (name[:-7] + "/weight_scale") if name.endswith("/weight") else "",
        (name[:-7] + "/scale") if name.endswith("/weight") else ""
    ]:
        if cand and cand in variables:
            scale = variables[cand]; break
    if scale is not None and w.dtype in (np.int8, np.int16, np.int32):
        wf = w.astype(np.float32)
        zp = variables.get(name + "_zero_point")
        if zp is not None:
            wf = wf - np.asarray(zp, dtype=np.float32)
        s = sanitize(scale)
        if s.size == 1:
            wf *= float(s.reshape(-1)[0])
        elif s.ndim == 1 and s.shape[0] == wf.shape[0]:
            wf *= s[:, None]
        elif s.shape == wf.shape:
            wf *= s
        else:
            try: wf *= s.reshape(-1, 1)
            except Exception: wf *= float(s.reshape(-1)[0])
        return sanitize(wf)
    return sanitize(w)

def infer_heads(q_out, kv_out, hidden_size):
    for hd in [256, 128, 64, 32]:
        if q_out % hd == 0 and kv_out % hd == 0:
            nh, nkv = q_out // hd, kv_out // hd
            if nh > 0 and nkv > 0 and nh % nkv == 0 and nh <= 128:
                return nh, nkv, hd
    return 8, 8, max(1, q_out // 8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="ct2_int8/model.bin")
    ap.add_argument("--output-dir", default="hf_model")
    args = ap.parse_args()

    bin_path = ensure_model_bin() if not os.path.exists(args.input) else args.input
    version, spec, variables = read_ct2_model(bin_path)
    deq = {n: dequantize(n, variables) for n in variables if not (n.endswith("_scale") or n.endswith("_zero_point"))}

    emb_key = next((k for k in deq if "embeddings/weight" in k), None)
    vocab_size, hidden_size = deq[emb_key].shape

    layers = {}
    for k in deq:
        m = re.search(r"layer_(\d+)/", k)
        if m: layers.setdefault(int(m.group(1)), []).append(k)
    num_layers = len(layers)

    sample_keys = layers.get(0, list(deq.keys()))
    ffn_keys = sorted([k for k in sample_keys if "ffn/linear_" in k and k.endswith("/weight")])
    inter_size = deq[ffn_keys[0]].shape[0] if ffn_keys else hidden_size * 4

    attn_keys = sorted([k for k in sample_keys if "self_attention/linear_" in k and k.endswith("/weight")])
    if len(attn_keys) >= 4:
        q_out = deq[attn_keys[0]].shape[0]
        kv_out = deq[attn_keys[1]].shape[0]
        num_heads, num_kv_heads, head_dim = infer_heads(q_out, kv_out, hidden_size)
    else:
        total_qkv = deq[attn_keys[0]].shape[0]
        w_o = deq[attn_keys[1]]
        if w_o.shape[0] == hidden_size:
            q_out = w_o.shape[1]
        elif w_o.shape[1] == hidden_size:
            q_out = w_o.shape[0]
        else:
            q_out = total_qkv // 3
        kv_out = max(1, (total_qkv - q_out) // 2)
        num_heads, num_kv_heads, head_dim = infer_heads(q_out, kv_out, hidden_size)

    hf = {"model.embed_tokens.weight": deq[emb_key]}
    for cand in ["decoder/project/layer_norm/weight", "decoder/layer_norm/weight", "project/layer_norm/weight"]:
        if cand in deq:
            hf["model.norm.weight"] = deq[cand]; break

    for li in sorted(layers):
        keys = layers[li]
        aks = sorted([k for k in keys if "self_attention/linear_" in k and k.endswith("/weight")])
        prefix = f"model.layers.{li}.self_attn"
        if len(aks) >= 4:
            hf[f"{prefix}.q_proj.weight"] = deq[aks[0]]
            hf[f"{prefix}.k_proj.weight"] = deq[aks[1]]
            hf[f"{prefix}.v_proj.weight"] = deq[aks[2]]
            hf[f"{prefix}.o_proj.weight"] = deq[aks[3]]
        else:
            w = deq[aks[0]]
            hf[f"{prefix}.q_proj.weight"] = w[:q_out]
            hf[f"{prefix}.k_proj.weight"] = w[q_out:q_out+kv_out]
            hf[f"{prefix}.v_proj.weight"] = w[q_out+kv_out:q_out+2*kv_out]
            hf[f"{prefix}.o_proj.weight"] = deq[aks[1]]

        fks = sorted([k for k in keys if "ffn/linear_" in k and k.endswith("/weight")])
        if len(fks) >= 3:
            hf[f"model.layers.{li}.mlp.gate_proj.weight"] = deq[fks[0]]
            hf[f"model.layers.{li}.mlp.up_proj.weight"] = deq[fks[1]]
            hf[f"model.layers.{li}.mlp.down_proj.weight"] = deq[fks[2]]
        elif len(fks) == 2:
            hf[f"model.layers.{li}.mlp.up_proj.weight"] = deq[fks[0]]
            hf[f"model.layers.{li}.mlp.down_proj.weight"] = deq[fks[1]]

        nks = [k for k in keys if "norm" in k.lower() and k.endswith("/weight")]
        for idx, k in enumerate(nks):
            t = deq[k]
            if abs(float(t.mean())) > 0.5: t = t - 1.0
            if idx == 0:
                hf[f"model.layers.{li}.input_layernorm.weight"] = sanitize(t)
            elif idx == 1:
                hf[f"model.layers.{li}.post_attention_layernorm.weight"] = sanitize(t)

    cfg = {
        "architectures": ["GemmaForCausalLM"],
        "model_type": "gemma",
        "vocab_size": int(vocab_size),
        "hidden_size": int(hidden_size),
        "intermediate_size": int(inter_size),
        "num_hidden_layers": int(num_layers),
        "num_attention_heads": int(num_heads),
        "num_key_value_heads": int(num_kv_heads),
        "head_dim": int(head_dim),
        "hidden_activation": "gelu_pytorch_tanh",
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 8192,
        "tie_word_embeddings": True,
        "torch_dtype": "float16",
    }

    os.makedirs(args.output_dir, exist_ok=True)
    out_sd = {}
    for k, v in hf.items():
        t = torch.from_numpy(sanitize(v)).to(torch.float16).contiguous()
        if t.numel() > 0:
            out_sd[k] = t
    save_file(out_sd, os.path.join(args.output_dir, "model.safetensors"))
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    for fn in ["tokenizer.json", "tokenizer_config.json", "shared_vocabulary.json", "parity.json"]:
        p = os.path.join("ct2_int8", fn)
        if os.path.exists(p): shutil.copy2(p, os.path.join(args.output_dir, fn))
    print(f"DONE: {len(out_sd)} tensors -> {args.output_dir}")

if __name__ == "__main__":
    main()
