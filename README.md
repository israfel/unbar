# unbar

去除"隔着栏杆拍视频"留下的散焦暗线和暗条。

*Removes the soft dark stripes left in tripod video shot through an out-of-focus railing. Mark the bars once on a single frame, and the tool estimates how much light each bar blocks and brightens those areas back. Documentation is in Chinese.*

相机架在三脚架上、紧贴栏杆拍远处时，栏杆严重散焦，不会挡住画面，只会留下一道道暗线。被挡掉的只是一部分光，所以可以估计出每个位置暗了多少，再乘回去。

![估计出的衰减图：越暗表示被栏杆挡掉的光越多](examples/attenuation.jpg)

## 适用条件

- 相机固定不动（三脚架），整段不变焦、不移动。
- 栏杆足够虚，只是让画面变暗，没有完全遮住后面的东西。
- 画面里走动的人没关系，估计时会用时间中值去掉。

## 安装

需要 Python 3.10 以上和 `ffmpeg` / `ffprobe`。

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

默认用 macOS 的硬件编码器 `hevc_videotoolbox`。其他系统请加 `--encoder libx265`。

## 用法

**1. 画标注图。** 从视频里截一帧，用纯色细线沿每根栏杆的中心画线，保存成 PNG：

- 红色 `#FF0000`：竖杆
- 黄色 `#FFFF00`：横杆

线画直、画准即可，粗细和深浅由程序估计。截图要保持完整画幅，不要裁剪。样例见 [examples/hints.png](examples/hints.png)（15 根竖杆、3 根横杆，这里去掉了底图，实际使用时画在截图上就行）。

**2. 先预览。** 只估计，不输出视频：

```bash
.venv/bin/python unbar.py input.mov --hints marked.png --preview
```

看 `input_unbar_compare.jpg`（左边处理前，右边处理后）。如果出现成对的亮边和暗边，说明标注没对准。

**3. 处理整段：**

```bash
.venv/bin/python unbar.py input.mov --hints marked.png --strength 0.8 --no-track -o output.mov
```

这是我自己最后用的参数。

**同一机位的多个视频可以共用一张标注图。** 每个视频会各自重新估计深浅和宽度，标注只提供位置。

### 参数

| 参数 | 说明 |
|---|---|
| `-o` | 输出文件，默认是 `<输入名>_unbar.<扩展名>` |
| `--hints` | 标注图。不给时自动寻找竖杆，效果不如标注，也不处理横杆 |
| `--strength` | 校正强度，默认 1.0。0.75–1.0 之间肉眼差别不大 |
| `--no-track` | 不跟踪栏杆晃动 |
| `--preview` | 只估计并输出诊断图 |
| `--ss` / `-t` | 只处理从某一秒开始的若干秒 |
| `--model` | 读取之前生成的 `_model.pkl`，跳过估计 |
| `--fps` | 估计时的抽帧率，默认 3，总共最多约 200 帧 |
| `--encoder` / `--bitrate` | 编码器和码率，码率默认跟随原片 |
| `--areas` | 实验功能：涂抹横杆影子的范围，做不限形状的补偿。实测不如只画线 |

`_model.pkl` 是 Python pickle 文件，加载时可以执行任意代码，只读取自己生成的。

除了视频，还会在输出旁边生成诊断图（`_compare.jpg`、`_bg_compare.jpg`、`_attenuation.jpg`、`_vprofile.png`）和模型文件（`_model.npz`、`_model.pkl`，4K 工作分辨率下共约 180 MB），确认效果后可以删掉。

## 原理

在线性光下，画面 = 透过率 × 场景。

1. **背景：** 抽样若干帧取时间中值，去掉走动的人。
2. **竖杆：** 透视让竖杆略微倾斜，倾斜量由标注线回归得到。每根杆用一个高斯形的暗带表示，拟合垂直于杆方向的亮度梯度，得到位置、宽度和深浅。
3. **横杆：** 分段拟合，允许宽度沿杆渐变，深浅和偏移整根共用，避免把场景本身的明暗当成栏杆。
4. **晃动（可选）：** 按时间窗估计栏杆的微小平移，让增益图跟着移动。
5. **校正：** 在 10-bit YUV 上乘以增益，亮度和色度同时处理，最多提亮 2.5 倍。

## 已知局限

- 栏杆最密的地方仍会有一些残留。
- 栏杆上的水滴之类带颜色、会随时间变化的斑块去不干净。
- 只在一组 8192×4320、30fps 的实拍素材上验证过。
- 输出固定为 10-bit 4:2:0 HEVC，并标记为 BT.709；HDR 或 Log 素材没有测试过。

## 许可

[MIT](LICENSE)
