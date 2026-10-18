"""Hunyuan3D 2.1 官方 Shape/Paint 在 Modal L40S 上的单文件部署入口。"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import modal


# ============================================================
# 01. 全局配置
# ============================================================

APP_NAME = "modal-lab-hunyuan3d-2-1"
GPU = "L40S"
MODEL = "tencent/Hunyuan3D-2.1"
UPSTREAM = "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1.git"
UPSTREAM_BRANCH = "main"
SAMPLE_URL = "https://raw.githubusercontent.com/VAST-AI-Research/TripoSR/main/examples/chair.png"
L40S_USD_PER_SECOND = 0.000542

SHAPE_STEPS = 50
SHAPE_GUIDANCE = 5.0
SHAPE_OCTREE = 384
SHAPE_CHUNKS = 8000
TEXTURE_SIZE = 4096

CODE = Path("/opt/Hunyuan3D-2.1")
WEIGHTS = Path("/weights")
OUTPUTS = Path("/outputs")

weights = modal.Volume.from_name("modal-lab-hunyuan3d21-weights", create_if_missing=True)
outputs = modal.Volume.from_name("modal-lab-hunyuan3d21-outputs", create_if_missing=True)
app = modal.App(APP_NAME)


# ============================================================
# 02. Modal 镜像：官方源码与依赖
# ============================================================

# 依赖版本沿用已使用的 PyTorch/CUDA 12.4 基线；新增 bpy 供官方 GLB 导出。
PIP = [
    "torch==2.5.1",
    "torchvision==0.20.1",
    "torchaudio==2.5.1",
    "setuptools==69.5.1",
    "wheel==0.44.0",
    "ninja==1.11.1.1",
    "pybind11==2.13.4",
    "numpy==1.26.4",
    "transformers==4.46.0",
    "diffusers==0.30.0",
    "accelerate==1.1.1",
    "pytorch-lightning==1.9.5",
    "torchmetrics==1.6.0",
    "huggingface-hub==0.30.2",
    "hf_xet==1.1.9",
    "safetensors==0.4.4",
    "scipy==1.14.1",
    "einops==0.8.0",
    "opencv-python-headless==4.10.0.84",
    "imageio==2.36.0",
    "scikit-image==0.24.0",
    "rembg==2.0.65",
    "realesrgan==0.3.0",
    "basicsr==1.4.2",
    "pymeshlab==2022.2.post3",
    "trimesh==4.4.7",
    "pygltflib==1.16.3",
    "xatlas==0.0.9",
    "omegaconf==2.3.0",
    "pyyaml==6.0.2",
    "Pillow==10.4.0",
    "tqdm==4.66.5",
    "psutil==6.0.0",
    "onnxruntime==1.16.3",
    "cupy-cuda12x==13.4.1",
    "timm==1.0.11",
    "torchdiffeq==0.2.5",
    "bpy==4.0.0",
]

image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.10")
    .apt_install(
        "git", "build-essential", "cmake", "ninja-build", "wget",
        "libgl1", "libegl1", "libglib2.0-0", "libsm6", "libxext6",
        "libxrender1", "libxi6", "libxkbcommon-x11-0", "libxxf86vm1",
    )
    .uv_pip_install(*PIP, extra_index_url="https://download.pytorch.org/whl/cu124")
    .env({
        "CUDA_HOME": "/usr/local/cuda",
        "TORCH_CUDA_ARCH_LIST": "8.9",
        "FORCE_CUDA": "1",
        "MAX_JOBS": "4",
        "CC": "gcc",
        "CXX": "g++",
        "HF_HOME": str(WEIGHTS / "hf"),
        "HUGGINGFACE_HUB_CACHE": str(WEIGHTS / "hf" / "hub"),
        "HY3DGEN_MODELS": str(WEIGHTS / "hy3dgen"),
        "PYTHONPATH": f"{CODE}:{CODE}/hy3dshape:{CODE}/hy3dpaint",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "PYTHONUNBUFFERED": "1",
    })
    # 强制重新执行 clone 层，确保构建时获取官方 main 最新 HEAD。
    # 若不设 force_build，Modal 镜像缓存可能一直复用旧的 Git 快照。
    .run_commands(
        f"git clone --depth=1 --branch {UPSTREAM_BRANCH} {UPSTREAM} {CODE} "
        f"&& git -C {CODE} rev-parse HEAD",
        force_build=True,
    )
    .run_commands(
        f"cd {CODE}/hy3dpaint/custom_rasterizer && pip install --no-build-isolation .",
        f"cd {CODE}/hy3dpaint/DifferentiableRenderer && bash compile_mesh_painter.sh",
        f"mkdir -p {CODE}/hy3dpaint/ckpt && "
        f"wget -q -O {CODE}/hy3dpaint/ckpt/RealESRGAN_x4plus.pth "
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    )
)


# ============================================================
# 03. 通用工具
# ============================================================

def _safe_name(name: str) -> str:
    """功能：清理输出文件名中的特殊字符。"""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in name).strip("_") or "mesh"


def _gpu() -> dict:
    """功能：返回当前 GPU 与 PyTorch/CUDA 版本。"""
    import torch
    return {
        "name": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
    }


def _fetch(url: str, dest: Path) -> None:
    """功能：将 HTTPS 文件下载到指定路径，限制最大 40 MiB。

    注意：只用于受信任的 CLI 输入，不是公共 API 的完整 SSRF 防护。
    """
    from urllib.parse import urlsplit

    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
        raise ValueError("only unauthenticated HTTPS URLs are supported")

    with urllib.request.urlopen(url, timeout=45) as response, dest.open("wb") as out:
        size = 0
        while chunk := response.read(1024 * 1024):
            size += len(chunk)
            if size > 40 * 1024 * 1024:
                raise ValueError("input file exceeds 40 MiB")
            out.write(chunk)


# ============================================================
# 04. GLB 检查：仅检查输出，不改写官方网格或材质
# ============================================================

def _check_glb(path: Path, require_pbr: bool = False) -> dict:
    """功能：检查 GLB 材质的 glTF 元数据，不修改原文件。

    说明：has_metallic_roughness_texture 仅代表材质引用存在；
          不代表纹理已经经过渲染验证。
    """
    import struct

    with path.open("rb") as f:
        header = f.read(20)
        if len(header) != 20 or header[:4] != b"glTF":
            raise RuntimeError(f"Invalid GLB header: {path}")
        json_size = struct.unpack_from("<I", header, 12)[0]
        data = json.loads(f.read(json_size).decode("utf-8"))

    materials = data.get("materials", [])
    base = any("baseColorTexture" in m.get("pbrMetallicRoughness", {}) for m in materials)
    metallic = any("metallicRoughnessTexture" in m.get("pbrMetallicRoughness", {}) for m in materials)
    normal = any("normalTexture" in m for m in materials)
    result = {
        "has_base_color_texture": base,
        "has_metallic_roughness_texture": metallic,
        "has_normal_texture": normal,
        "material_count": len(materials),
    }
    if require_pbr and not (base and metallic):
        raise RuntimeError(f"Incomplete PBR GLB ({result}): {path}")
    return result


# ============================================================
# 05. 结果保存：GLB、官方 OBJ/MTL/贴图及性能记录
# ============================================================

def _publish(mesh: Path, name: str, meta: dict, input_image: Path, obj: Path | None = None) -> dict:
    """功能：保存生成结果到 Modal Volume。

    说明：除了 GLB，Paint 任务还保留官方导出的 OBJ/MTL/贴图文件，
          避免官方 GLB 不含某些 PBR 通道时丢失原始纹理。
    """
    name = _safe_name(name)
    mesh_dir = OUTPUTS / "meshes"
    input_dir = OUTPUTS / "inputs"
    bench_dir = OUTPUTS / "benchmarks"
    for directory in (mesh_dir, input_dir, bench_dir):
        directory.mkdir(parents=True, exist_ok=True)

    dest = mesh_dir / f"{name}.glb"
    shutil.copy2(mesh, dest)
    shutil.copy2(mesh, mesh_dir / "latest.glb")
    shutil.copy2(input_image, input_dir / f"{name}{input_image.suffix.lower()}")

    source_files = []
    if obj is not None:
        source_dir = mesh_dir / f"{name}_source"
        source_dir.mkdir(parents=True, exist_ok=True)
        for path in obj.parent.glob(f"{obj.stem}.*"):
            if path.suffix.lower() in {".obj", ".mtl", ".jpg", ".jpeg", ".png"}:
                shutil.copy2(path, source_dir / path.name)
                source_files.append(f"meshes/{name}_source/{path.name}")
        for path in obj.parent.glob(f"{obj.stem}_*"):
            if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                shutil.copy2(path, source_dir / path.name)
                source_files.append(f"meshes/{name}_source/{path.name}")

    meta = {
        **meta,
        "bytes": dest.stat().st_size,
        "volume": "modal-lab-hunyuan3d21-outputs",
        "volume_file": f"meshes/{dest.name}",
        "source_files": source_files,
    }
    content = json.dumps(meta, ensure_ascii=False, indent=2)
    (mesh_dir / f"{name}_meta.json").write_text(content, encoding="utf-8")
    (mesh_dir / "latest_meta.json").write_text(content, encoding="utf-8")
    (bench_dir / f"{name}.json").write_text(content, encoding="utf-8")
    outputs.commit()
    return meta


# ============================================================
# 06. Modal Worker：直接使用腾讯官方 Shape/Paint Pipeline
# ============================================================

@app.cls(
    image=image,
    gpu=GPU,
    cpu=8,
    memory=32768,
    timeout=30 * 60,
    scaledown_window=300,
    max_containers=1,
    volumes={str(WEIGHTS): weights, str(OUTPUTS): outputs},
)
class Hunyuan3D21:
    @modal.enter()
    def load(self) -> None:
        """功能：初始化环境并加载腾讯官方 Shape Pipeline。"""
        import torch

        os.chdir(CODE)
        for path in (CODE, CODE / "hy3dshape", CODE / "hy3dpaint"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))

        from torchvision_fix import apply_fix
        apply_fix()

        gpu_info = _gpu()
        if gpu_info["capability"] != [8, 9]:
            raise RuntimeError(f"expected L40S sm_89, got {gpu_info}")

        # 记录镜像构建时实际克隆的 Commit；不能将分支名当成 Commit。
        self.upstream_commit = subprocess.check_output(
            ["git", "-C", str(CODE), "rev-parse", "HEAD"], text=True
        ).strip()

        from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

        print(f"[load] official Shape: {MODEL}", flush=True)
        self.shape = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(MODEL)
        self.shape.to("cuda")
        self.paint = None
        self.paint_key = None
        self.remover = None

        torch.cuda.synchronize()
        weights.commit()
        print(f"[ready] {json.dumps(gpu_info)}", flush=True)

    def _load_paint(self, max_num_view: int, resolution: int):
        """功能：加载或复用官方 Paint Pipeline；不替换官方网格处理函数。"""
        from textureGenPipeline import Hunyuan3DPaintConfig, Hunyuan3DPaintPipeline

        key = (max_num_view, resolution)
        if self.paint is not None and self.paint_key == key:
            return self.paint

        config = Hunyuan3DPaintConfig(max_num_view, resolution)
        config.realesrgan_ckpt_path = str(CODE / "hy3dpaint/ckpt/RealESRGAN_x4plus.pth")
        config.multiview_cfg_path = str(CODE / "hy3dpaint/cfgs/hunyuan-paint-pbr.yaml")
        config.custom_pipeline = str(CODE / "hy3dpaint/hunyuanpaintpbr")
        config.multiview_pretrained_path = MODEL
        config.texture_size = TEXTURE_SIZE

        print(f"[load] official Paint views={max_num_view} resolution={resolution}", flush=True)
        self.paint = Hunyuan3DPaintPipeline(config)
        self.paint_key = key
        weights.commit()
        return self.paint

    @modal.method()
    def probe(self) -> dict:
        """功能：检查 GPU、官方源码版本、Blender 与自定义 CUDA 扩展。"""
        import bpy
        import custom_rasterizer
        import pymeshlab

        return {
            "app": APP_NAME,
            "model": MODEL,
            "upstream_branch": UPSTREAM_BRANCH,
            "upstream_commit": self.upstream_commit,
            "gpu": _gpu(),
            "blender": list(bpy.app.version),
            "pymeshlab": hasattr(pymeshlab, "MeshSet"),
            "custom_rasterizer": callable(custom_rasterizer.rasterize),
        }

    @modal.method()
    def generate(
        self,
        image_url: str = SAMPLE_URL,
        output_name: str = "smoke_l40s",
        mode: str = "full",
        seed: int = 42,
        max_num_view: int = 6,
        paint_resolution: int = 512,
        mesh_url: str = "",
        steps: int = SHAPE_STEPS,
        guidance_scale: float = SHAPE_GUIDANCE,
        octree_resolution: int = SHAPE_OCTREE,
    ) -> dict:
        """功能：下载图片，调用官方 Shape/Paint，检查并保存生成结果。

        说明：shape 只生成网格；full 生成网格及纹理；
              paint_only 使用已有 GLB，仅执行官方 Paint。
        """
        import torch
        from PIL import Image
        from hy3dshape.rembg import BackgroundRemover
        from hy3dpaint.convert_utils import create_glb_with_pbr_materials

        # --- 01. 参数检查 ---
        if mode not in {"shape", "full", "paint_only"}:
            raise ValueError("mode must be shape, full or paint_only")
        if mode == "paint_only" and not mesh_url:
            raise ValueError("paint_only requires mesh_url")
        if not 1 <= steps <= 100 or not 64 <= octree_resolution <= 512:
            raise ValueError("invalid Shape steps or octree_resolution")
        if not 1 <= max_num_view <= 9 or paint_resolution not in (512, 768, 1024):
            raise ValueError("invalid Paint views or resolution")

        request_started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="hunyuan3d21-") as temp_dir:
            work = Path(temp_dir)

            # --- 02. 下载图片、准备透明背景 ---
            preprocess_started = time.perf_counter()
            image_path = work / "downloaded_image"
            _fetch(image_url, image_path)
            image = Image.open(image_path).convert("RGBA")
            if min(image.getchannel("A").getextrema()) >= 250:
                if self.remover is None:
                    self.remover = BackgroundRemover()
                image = self.remover(image.convert("RGB"))
            foreground = work / "input.png"
            image.save(foreground)
            preprocess_seconds = time.perf_counter() - preprocess_started

            # --- 03. 官方 Shape 生成或复用已有 GLB ---
            torch.cuda.reset_peak_memory_stats()
            shape_glb = work / "shape.glb"
            shape_seconds = 0.0
            if mode == "paint_only":
                _fetch(mesh_url, shape_glb)
            else:
                shape_started = time.perf_counter()
                mesh = self.shape(
                    image=image,
                    num_inference_steps=steps,
                    guidance_scale=guidance_scale,
                    octree_resolution=octree_resolution,
                    num_chunks=SHAPE_CHUNKS,
                    generator=torch.Generator("cuda").manual_seed(seed),
                )[0]
                torch.cuda.synchronize()
                shape_seconds = time.perf_counter() - shape_started
                mesh.export(shape_glb)

            # --- 04. 官方 Paint：Remesh、UV、Baking、PBR GLB 导出 ---
            result_glb = shape_glb
            source_obj = None
            paint_load_seconds = 0.0
            paint_seconds = 0.0
            if mode in {"full", "paint_only"}:
                paint_load_started = time.perf_counter()
                paint = self._load_paint(max_num_view, paint_resolution)
                paint_load_seconds = time.perf_counter() - paint_load_started

                paint_started = time.perf_counter()
                source_obj = work / "textured.obj"
                paint(
                    mesh_path=str(shape_glb),
                    image_path=str(foreground),
                    output_mesh_path=str(source_obj),
                    use_remesh=True,
                    save_glb=False,
                )
                # 与官方 gradio_app.py 一致：使用官方 PBR 转换函数，
                # 而不是默认的 Blender OBJ -> GLB 简单导出路径。
                result_glb = source_obj.with_suffix(".glb")
                textures = {
                    "albedo": str(source_obj.with_suffix(".jpg")),
                    "metallic": str(source_obj.with_name(source_obj.stem + "_metallic.jpg")),
                    "roughness": str(source_obj.with_name(source_obj.stem + "_roughness.jpg")),
                }
                for texture_path in textures.values():
                    if not Path(texture_path).is_file():
                        raise RuntimeError(f"official Paint texture missing: {texture_path}")
                create_glb_with_pbr_materials(str(source_obj), textures, str(result_glb))
                torch.cuda.synchronize()
                paint_seconds = time.perf_counter() - paint_started

            # --- 05. 检查官方 GLB 输出，不修改材质 ---
            if not result_glb.is_file():
                raise RuntimeError(f"official pipeline did not produce GLB: {result_glb}")
            glb_info = _check_glb(result_glb, require_pbr=(mode != "shape"))

            # --- 06. 统计生成耗时与显存 ---
            total_seconds = time.perf_counter() - request_started
            peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3

            # --- 07. 保存结果与返回元数据 ---
            return _publish(
                result_glb,
                output_name,
                {
                    "model": MODEL,
                    "upstream_branch": UPSTREAM_BRANCH,
                    "upstream_commit": self.upstream_commit,
                    "gpu": _gpu(),
                    "mode": mode,
                    "seed": seed,
                    "shape_steps": steps if mode != "paint_only" else None,
                    "shape_guidance": guidance_scale if mode != "paint_only" else None,
                    "shape_octree_resolution": octree_resolution if mode != "paint_only" else None,
                    "max_num_view": max_num_view if mode != "shape" else None,
                    "paint_resolution": paint_resolution if mode != "shape" else None,
                    "texture_size": TEXTURE_SIZE if mode != "shape" else None,
                    "glb_material": glb_info,
                    "seconds_preprocess": round(preprocess_seconds, 2),
                    "seconds_shape": round(shape_seconds, 2),
                    "seconds_paint_load": round(paint_load_seconds, 2),
                    "seconds_paint": round(paint_seconds, 2),
                    "seconds_total": round(total_seconds, 2),
                    "peak_vram_gb": round(peak_vram_gb, 2),
                    "estimated_cost_usd": round(total_seconds * L40S_USD_PER_SECOND, 4),
                },
                foreground,
                obj=source_obj,
            )


# ============================================================
# 07. CLI：兼容已有 status / probe / smoke 命令
# ============================================================

def build_parser() -> argparse.ArgumentParser:
    """功能：定义命令行参数。"""
    parser = argparse.ArgumentParser(description="022 Hunyuan3D-2.1 official on Modal L40S")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="查看本地配置，不启动 GPU")
    sub.add_parser("probe", help="检查远程 CUDA / Blender 环境")
    smoke = sub.add_parser("smoke", help="运行一次 Shape/Paint 生成")
    smoke.add_argument("--i-know-this-costs-money", action="store_true")
    smoke.add_argument("--dry-run", action="store_true")
    smoke.add_argument("--image-url", default=SAMPLE_URL)
    smoke.add_argument("--output-name", default="smoke_l40s")
    smoke.add_argument("--mode", choices=["shape", "full", "paint_only"], default="full")
    smoke.add_argument("--mesh-url", default="")
    smoke.add_argument("--steps", type=int, default=SHAPE_STEPS)
    smoke.add_argument("--guidance-scale", type=float, default=SHAPE_GUIDANCE)
    smoke.add_argument("--octree-resolution", type=int, default=SHAPE_OCTREE)
    smoke.add_argument("--seed", type=int, default=42)
    smoke.add_argument("--max-num-view", type=int, default=6)
    smoke.add_argument("--paint-resolution", type=int, default=512)
    return parser


def parse_cli(argv: list[str] | tuple[str, ...]) -> argparse.Namespace:
    """功能：解析命令行参数。"""
    return build_parser().parse_args(list(argv))


def local_status() -> dict:
    """功能：报告镜像构建策略及当前固定配置。"""
    return {
        "experiment": "022-hunyuan3d-2.1",
        "app": APP_NAME,
        "gpu": GPU,
        "model": MODEL,
        "upstream": UPSTREAM,
        "upstream_branch": UPSTREAM_BRANCH,
        "cuda": "12.4.1",
        "torch": "2.5.1",
        "cuda_arch": "8.9",
        "shape_steps": SHAPE_STEPS,
        "shape_octree_resolution": SHAPE_OCTREE,
        "weights_volume": "modal-lab-hunyuan3d21-weights",
        "outputs_volume": "modal-lab-hunyuan3d21-outputs",
    }


def smoke_plan(args: argparse.Namespace) -> dict:
    """功能：整理 smoke 参数，仅用于本地预览。"""
    return {
        "action": "smoke",
        "gpu": GPU,
        "image_url": args.image_url,
        "output_name": args.output_name,
        "mode": args.mode,
        "seed": args.seed,
        "max_num_view": args.max_num_view,
        "paint_resolution": args.paint_resolution,
        "mesh_url": args.mesh_url,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "octree_resolution": args.octree_resolution,
    }


@app.local_entrypoint()
def main(*argv: str) -> None:
    """功能：保留旧版 CLI 和 Modal 本地入口的用法。"""
    args = parse_cli(argv)
    if args.command == "status":
        print(json.dumps(local_status(), ensure_ascii=False, indent=2))
        return

    worker = Hunyuan3D21()
    if args.command == "probe":
        print(worker.probe.remote())
        return

    if args.dry_run:
        print(json.dumps(smoke_plan(args), ensure_ascii=False, indent=2))
        return
    if not args.i_know_this_costs_money:
        raise SystemExit("smoke requires --i-know-this-costs-money")
    print(worker.generate.remote(
        image_url=args.image_url,
        output_name=args.output_name,
        mode=args.mode,
        seed=args.seed,
        max_num_view=args.max_num_view,
        paint_resolution=args.paint_resolution,
        mesh_url=args.mesh_url,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        octree_resolution=args.octree_resolution,
    ))


if __name__ == "__main__":
    main(*sys.argv[1:])
