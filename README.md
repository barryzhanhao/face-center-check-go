# face-center-check (Go 版)

人脸检测 + 居中判断 + 识别的 Go 实现。

功能与 [Python 版](../face-center-check) 对等：

| 功能 | Go | Python |
|------|----|--------|
| 人脸检测 | Pigo（纯 Go，234KB 级联文件） | InsightFace RetinaFace（326MB 模型） |
| 居中判断 | ✅ 三维度 | ✅ 三维度 |
| 头部偏转 yaw | 瞳孔 + 特征点估算 | 5 点 landmark |
| 人脸识别 | ONNX Runtime + ArcFace | InsightFace embedding |
| 图片标注 | 纯标准库（像素字体） | OpenCV |
| JSON 输出 | ✅ | ❌ |

## 快速开始

```bash
# 1. 下载依赖文件 + 编译
make setup build

# 2. 检测 + 居中判断
./bin/face-check -cascade assets/cascade photo.jpg

# 3. 人脸识别（先安装 ONNX Runtime 并准备 ArcFace 模型）
brew install onnxruntime                                # 安装 ONNX Runtime
cp ~/.insightface/models/buffalo_l/w600k_r50.onnx models/  # 复用 Python 下载的模型

./bin/face-check -cascade assets/cascade -models models \
  --ref 张浩=zhanghao.jpg photo.jpg -o output.jpg
```

## 使用示例

```bash
# 仅检测 + 居中判断
./bin/face-check -cascade assets/cascade photo.jpg

# 人脸识别（同一个人 sim≈1.0，不同人 sim≈0.0~0.2）
./bin/face-check -cascade assets/cascade -models models \
  --ref 张浩=zhanghao.jpg photo.jpg -o output.jpg

# 多人注册
./bin/face-check -cascade assets/cascade -models models \
  --ref 张浩=zhanghao.jpg --ref 张三=zhangsan.jpg photo.jpg

# JSON 输出（适合程序调用）
./bin/face-check -cascade assets/cascade --json photo.jpg
```

## 命令行参数

```
用法: face-check [选项] <图片路径>

选项:
  -cascade string      Pigo 级联目录（含 facefinder / puploc / lps/）
  -models string       ONNX 模型目录（默认 ~/.insightface/models/buffalo_l）
  -ref value           注册人脸: --ref 姓名=图片路径（可多次）
  -output string       输出标注图片路径
  -center-tol float    偏移容忍度（默认 0.20）
  -size-min float      人脸最小画面占比（默认 0.08）
  -size-max float      人脸最大画面占比（默认 0.70）
  -angle-max float     最大偏转角（度，默认 15）
  -threshold float     识别阈值（默认 0.22）
  -json                以 JSON 格式输出
  -verbose             显示详细输出
```

## 居中判断标准

与 Python 版完全一致，三个维度全部通过才算合格：

1. **位置偏移**：人脸中心偏离画面中心 ≤ `center-tol`（默认 20%）
2. **画面占比**：人脸占画面 `size-min` ~ `size-max`（默认 8%~70%）
3. **头部偏转**：yaw 角 ≤ `angle-max`（默认 15°）

## 架构

```
main.go              CLI 入口 + 编排
internal/
├── face.go          数据类型 + 居中判断逻辑（纯 Go）
├── detector.go      Pigo 人脸检测器
├── recognizer.go    ONNX Runtime ArcFace 识别器
└── draw.go          图片标注（像素字体，零依赖）
```

## 依赖

| 依赖 | 用途 | 类型 |
|------|------|------|
| [Pigo](https://github.com/esimov/pigo) | 人脸检测 + 瞳孔/特征点检测 | 纯 Go |
| [ONNX Runtime Go](https://github.com/yalue/onnxruntime_go) | ArcFace 模型推理 | Go + 原生库 |
| InsightFace ArcFace | 人脸特征提取（w600k_r50.onnx） | ONNX 模型文件 |
| Homebrew onnxruntime | ONNX Runtime 原生库 | 系统库 |

## 完整搭建流程

```bash
# 1. 初始化
git clone <repo>
cd face-center-check-go
make setup build

# 2. 安装 ONNX Runtime（macOS）
brew install onnxruntime

# 3. 获取 ArcFace 模型（从 Python insightface 复制）
cp ~/.insightface/models/buffalo_l/w600k_r50.onnx models/

# 4. 使用
./bin/face-check -cascade assets/cascade -models models \
  --ref 张浩=1.jpg 1.jpg -o output.jpg
```
