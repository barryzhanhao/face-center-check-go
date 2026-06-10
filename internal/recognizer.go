package facecheck

import (
	"fmt"
	"image"
	"image/color"
	"math"
	"os"
	"runtime"

	ort "github.com/yalue/onnxruntime_go"
)

// ---------- ONNX Runtime ArcFace 识别器 ----------

// ArcFaceRecognizer 使用 InsightFace ArcFace ONNX 模型提取人脸特征。
// 需要系统已安装 ONNX Runtime 原生库。
type ArcFaceRecognizer struct {
	session *ort.DynamicAdvancedSession
	ready   bool
}

// NewArcFaceRecognizer 创建识别器。
// modelPath 指向 ArcFace ONNX 模型文件。
func NewArcFaceRecognizer(modelPath string) (*ArcFaceRecognizer, error) {
	// 自动检测 ONNX Runtime 库路径
	if err := initORTLib(); err != nil {
		return nil, fmt.Errorf("ONNX Runtime 初始化失败: %w", err)
	}

	if _, err := os.Stat(modelPath); err != nil {
		return nil, fmt.Errorf("模型文件不存在: %s", modelPath)
	}

	// 创建 session options
	options, err := ort.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("创建 SessionOptions: %w", err)
	}
	// 不需要时释放
	defer options.Destroy()

	session, err := ort.NewDynamicAdvancedSession(
		modelPath,
		[]string{"input.1"},
		[]string{"683"},
		options,
	)
	if err != nil {
		return nil, fmt.Errorf("创建 ONNX session: %w", err)
	}

	return &ArcFaceRecognizer{
		session: session,
		ready:   true,
	}, nil
}

// initORTLib 自动寻找并设置 ONNX Runtime 共享库路径
func initORTLib() error {
	libPaths := []string{}

	switch runtime.GOOS {
	case "darwin":
		libPaths = []string{
			"/usr/local/lib/libonnxruntime.dylib",
			"/opt/homebrew/lib/libonnxruntime.dylib",
			os.Getenv("HOME") + "/.local/lib/libonnxruntime.dylib",
		}
	case "linux":
		libPaths = []string{
			"/usr/lib/libonnxruntime.so",
			"/usr/local/lib/libonnxruntime.so",
			"/usr/lib/x86_64-linux-gnu/libonnxruntime.so",
		}
	}

	for _, p := range libPaths {
		if _, err := os.Stat(p); err == nil {
			ort.SetSharedLibraryPath(p)
			break
		}
	}

	return ort.InitializeEnvironment()
}

// Extract 从图像中提取人脸 embedding。
// 使用 bbox 区域裁切后预处理，通过 ArcFace 模型推理得到 512 维向量。
func (r *ArcFaceRecognizer) Extract(img image.Image, bbox BBox, landmarks []Point) ([]float64, error) {
	if !r.ready {
		return nil, fmt.Errorf("识别器未初始化")
	}

	// 裁剪人脸区域
	cropped := cropFace(img, bbox)

	// 预处理：缩放 + 归一化
	inputTensor, err := preprocess(cropped)
	if err != nil {
		return nil, fmt.Errorf("预处理失败: %w", err)
	}
	defer inputTensor.Destroy()

	// 创建输出 tensor（自动分配）
	outputTensor, err := ort.NewEmptyTensor[float32](
		ort.NewShape(1, 512),
	)
	if err != nil {
		return nil, fmt.Errorf("创建输出 tensor: %w", err)
	}
	defer outputTensor.Destroy()

	// 推理
	err = r.session.Run(
		[]ort.Value{inputTensor},
		[]ort.Value{outputTensor},
	)
	if err != nil {
		return nil, fmt.Errorf("ONNX 推理失败: %w", err)
	}

	// 提取结果并 L2 归一化
	raw := outputTensor.GetData()
	emb := make([]float64, len(raw))
	var sumSq float64
	for i, v := range raw {
		f := float64(v)
		emb[i] = f
		sumSq += f * f
	}
	norm := math.Sqrt(sumSq)
	if norm > 0 {
		for i := range emb {
			emb[i] /= norm
		}
	}

	return emb, nil
}

// Compare 计算两个归一化 embedding 的余弦相似度（点积）。
func (r *ArcFaceRecognizer) Compare(emb1, emb2 []float64) (float64, error) {
	if len(emb1) != len(emb2) {
		return 0, fmt.Errorf("维度不一致: %d vs %d", len(emb1), len(emb2))
	}
	var dot float64
	for i := range emb1 {
		dot += emb1[i] * emb2[i]
	}
	return dot, nil
}

// Close 释放资源
func (r *ArcFaceRecognizer) Close() {
	if r.session != nil {
		r.session.Destroy()
	}
	// 注意：DestroyEnvironment 会全局释放，不能在多个 session 间重复调用
}

// ---------- 图像预处理 ----------

// cropFace 从原图中裁剪人脸区域
func cropFace(img image.Image, bbox BBox) image.Image {
	bounds := img.Bounds()
	margin := int(float64(bbox.Width()) * 0.2)

	x0 := clamp(bbox.X1-margin, bounds.Min.X, bounds.Max.X)
	y0 := clamp(bbox.Y1-margin, bounds.Min.Y, bounds.Max.Y)
	x1 := clamp(bbox.X2+margin, bounds.Min.X, bounds.Max.X)
	y1 := clamp(bbox.Y2+margin, bounds.Min.Y, bounds.Max.Y)

	return &subImage{img, image.Rect(x0, y0, x1, y1)}
}

// preprocess 将人脸图像转为 ArcFace 输入张量 (1,3,112,112) float32
func preprocess(img image.Image) (*ort.Tensor[float32], error) {
	bounds := img.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()

	// ArcFace 标准输入: NCHW, BGR, [0,1]
	tensor := make([]float32, 1*3*112*112)

	for c := 0; c < 3; c++ {
		for y := 0; y < 112; y++ {
			for x := 0; x < 112; x++ {
				srcX := float64(x) * float64(w-1) / 111.0
				srcY := float64(y) * float64(h-1) / 111.0

				// 最近邻采样（简单）
				px := int(math.Round(srcX))
				py := int(math.Round(srcY))
				px = clamp(px, 0, w-1)
				py = clamp(py, 0, h-1)

				r, g, b, _ := img.At(bounds.Min.X+px, bounds.Min.Y+py).RGBA()

				var val float32
				switch c {
				case 0: // B
					val = float32(b) / 65535.0
				case 1: // G
					val = float32(g) / 65535.0
				case 2: // R
					val = float32(r) / 65535.0
				}
				tensor[c*112*112+y*112+x] = val
			}
		}
	}

	return ort.NewTensor(
		ort.NewShape(1, 3, 112, 112),
		tensor,
	)
}

// subImage 实现 image.Image 接口，用于在指定区域
type subImage struct {
	img    image.Image
	bounds image.Rectangle
}

func (s *subImage) ColorModel() color.Model  { return s.img.ColorModel() }
func (s *subImage) Bounds() image.Rectangle    { return s.bounds }
func (s *subImage) At(x, y int) color.Color    { return s.img.At(x, y) }
