# 022 · Hunyuan3D 2.1（腾讯官方 Pipeline / Modal L40S）

此实验保留一个部署入口 **app.py**，直接使用腾讯官方 Shape、Paint、网格处理和 PBR GLB 转换，不维护自己版本的 Remesh / UV / Blender 转换器。

## 官方源码

- 仓库：https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1
- 分支：**main**（每次 Modal 镜像构建重新浅克隆最新 HEAD）
- 镜像内部路径：/opt/Hunyuan3D-2.1
- PC2 上的参考源码：upstream/（depth=1，已从本项目 Git 忽略）
- 2026-10-18 查询到的 main HEAD：82920d643c0dc2f7bfd7255f45f62d386edfe60c
- 新版本实际使用的 Commit 会通过 probe() / 输出 JSON 记录；并非永远固定为上述 SHA。

**重要：** 使用 run_commands(force_build=True) 确保每次构建重新拉取 main，因此每次启动任务可能触发重新克隆、重新编译 CUDA 扩展。可以获得更新，但无法保证未来官方 Commit 向后兼容。要稳定复现某次结果，请记录输出里的 upstream_commit。

## 环境

- Modal L40S（sm_89）
- CUDA 12.4.1、PyTorch 2.5.1、Python 3.10
- 官方权重：tencent/Hunyuan3D-2.1
- 官方 custom_rasterizer / mesh_inpaint_processor 在镜像构建阶段编译
- 使用官方 Trimesh + PyMeshLab 网格简化，默认 40,000 面
- Paint 使用官方多视角生成、UV、纹理烘焙和修复
- PBR GLB 调用官方 gradio_app.py 所使用的 create_glb_with_pbr_materials()
- 不启用 FlashVDM、torch.compile、第三方加速或自定义 Monkey Patch

## 使用命令

从 modal-lab 根目录：

```powershell
python main.py 022 status
python main.py 022 smoke --dry-run
python main.py 022 probe
python main.py 022 smoke --i-know-this-costs-money --mode shape
python main.py 022 smoke --i-know-this-costs-money --mode full
```

在当前目录亦可直接运行：

```powershell
modal run app.py status
modal run app.py smoke --dry-run
modal run app.py probe
modal run app.py smoke --i-know-this-costs-money --mode full
```

shape 只生成 Shape GLB；full 执行 Shape + Paint；paint_only 需要 --mesh-url 传入公开 HTTPS GLB。

默认参考图片为 TripoSR 项目的 chair.png，Seed=42、Shape 50 步、Octree=384、Paint 6 views、512 分辨率、4096 纹理。

## 输出

Modal Volume：`modal-lab-hunyuan3d21-outputs`

```text
meshes/<name>.glb
meshes/<name>_meta.json
meshes/<name>_source/   # Paint 官方 OBJ/MTL 和原始 Albedo/Metallic/Roughness 贴图
benchmarks/<name>.json
inputs/<name>.png
```

对 full / paint_only 会检查 GLB 的 Base Color 与 Metallic-Roughness 贴图引用；原始 OBJ、MTL 和贴图也会单独存档，便于检查导出质量。

注意：官方 PBR 转换函数在当前工作目录创建临时文件（temp.glb、mr_combined.png），本实验单 Worker 串行使用；若未来开启单容器并发，应先处理这个官方函数的共享临时文件风险。

## 现状与验证边界

- 已进行本地 Python 语法、CLI、单元测试和源码调用路径检查。
- **尚未在 Modal 上对重写版完成付费 GPU 全流程验证**，不能把此前的 29.95 秒 Shape / 89.43 秒 Full 视为新脚本实测成绩。
- 不面向不可信用户公开输入 URL；_fetch() 不是完整 SSRF 防护。
- paint_only 当前仍需先加载 Shape（与旧脚本一致）。
- 用户原有备份 app-副本.py 保留，已有 viewer/ 产物不受影响。

腾讯官方模型及源码遵循其仓库中的授权条款。
