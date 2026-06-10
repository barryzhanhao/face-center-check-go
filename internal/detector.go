package facecheck

import (
	"fmt"
	"image"
	"os"
	"path/filepath"

	pigo "github.com/esimov/pigo/core"
)

// ---------- Pigo 人脸检测器 ----------

const (
	minFaceSize  = 80
	maxFaceSize  = 800
	shiftFactor  = 0.15
	scaleFactor  = 1.1
	iouThreshold = 0.2
)

// PigoDetector 基于 Pigo 的人脸检测器（纯 Go）
type PigoDetector struct {
	cascadeDir string

	classifier  *pigo.Pigo
	puplCascade *pigo.PuplocCascade
	flpCascades map[string][]*pigo.FlpCascade

	ready bool
}

// NewPigoDetector 创建 Pigo 检测器。
// cascadeDir 指向包含 facefinder / puploc / lps/ 的目录。
func NewPigoDetector(cascadeDir string) (*PigoDetector, error) {
	if cascadeDir == "" {
		cascadeDir = "assets/cascade"
	}

	d := &PigoDetector{
		cascadeDir: cascadeDir,
	}

	// 1) 加载主级联（人脸检测）
	cascadePath := filepath.Join(cascadeDir, "facefinder")
	cascadeData, err := os.ReadFile(cascadePath)
	if err != nil {
		return nil, fmt.Errorf("读取级联文件 %s: %w", cascadePath, err)
	}

	pg := pigo.NewPigo()
	classifier, err := pg.Unpack(cascadeData)
	if err != nil {
		return nil, fmt.Errorf("解包级联: %w", err)
	}
	d.classifier = classifier

	// 2) 加载瞳孔检测级联
	puplPath := filepath.Join(cascadeDir, "puploc")
	puplData, err := os.ReadFile(puplPath)
	if err == nil {
		plc := pigo.NewPuplocCascade()
		puplCascade, err := plc.UnpackCascade(puplData)
		if err == nil {
			d.puplCascade = puplCascade
		}
	}

	// 3) 加载面部特征点级联（lps/ 目录）
	lpsDir := filepath.Join(cascadeDir, "lps")
	lpsData, err := os.ReadDir(lpsDir)
	if err == nil && len(lpsData) > 0 {
		flp := pigo.NewPuplocCascade()
		cascades, err := flp.ReadCascadeDir(lpsDir)
		if err == nil {
			d.flpCascades = cascades
		}
	}

	d.ready = true
	return d, nil
}

// Detect 检测图片中的人脸，返回 FaceResult。
func (d *PigoDetector) Detect(img image.Image) ([]FaceResult, error) {
	if !d.ready {
		return nil, fmt.Errorf("检测器未初始化")
	}

	bounds := img.Bounds()
	imgW := bounds.Dx()
	imgH := bounds.Dy()

	// 转为灰度像素
	pixels := pigo.RgbToGrayscale(img)

	// 图像参数
	imgParams := pigo.ImageParams{
		Pixels: pixels,
		Rows:   imgH,
		Cols:   imgW,
		Dim:    bounds.Max.X,
	}

	// 运行级联分类器
	dets := d.classifier.RunCascade(
		pigo.CascadeParams{
			MinSize:     minFaceSize,
			MaxSize:     maxFaceSize,
			ShiftFactor: shiftFactor,
			ScaleFactor: scaleFactor,
			ImageParams: imgParams,
		},
		0.0, // 不旋转
	)

	// NMS 去重
	dets = d.classifier.ClusterDetections(dets, iouThreshold)

	if len(dets) == 0 {
		return nil, nil
	}

	cfg := DefaultConfig()
	results := make([]FaceResult, 0, len(dets))

	for i, det := range dets {
		// 检测框
		half := det.Scale / 2
		bbox := BBox{
			X1: clamp(det.Col-half, 0, imgW),
			Y1: clamp(det.Row-half, 0, imgH),
			X2: clamp(det.Col+half, 0, imgW),
			Y2: clamp(det.Row+half, 0, imgH),
		}

		detScore := float64(det.Q) / 1000.0
		if detScore > 1 {
			detScore = 1
		}

		// 检测面部关键点
		landmarks := d.detectLandmarks(imgParams, det)

		results = append(results, FaceResult{
			Index:     i,
			BBox:      bbox,
			DetScore:  detScore,
			Embedding: nil,
			Identity:  "unknown",
			Centering: CheckCentering(bbox, landmarks, imgW, imgH, cfg),
		})
	}

	return results, nil
}

// detectLandmarks 检测面部关键点：瞳孔、鼻子等
func (d *PigoDetector) detectLandmarks(imgParams pigo.ImageParams, det pigo.Detection) []Point {
	landmarks := make([]Point, 5)

	if d.puplCascade == nil {
		return landmarks
	}

	// 检测瞳孔
	perturbs := 63

	// 左眼
	leftEye := &pigo.Puploc{
		Row:      det.Row - det.Scale/5,
		Col:      det.Col - det.Scale/5,
		Scale:    float32(det.Scale) * 0.3,
		Perturbs: perturbs,
	}
	leftResult := d.puplCascade.RunDetector(*leftEye, imgParams, 0.0, false)

	// 右眼
	rightEye := &pigo.Puploc{
		Row:      det.Row - det.Scale/5,
		Col:      det.Col + det.Scale/5,
		Scale:    float32(det.Scale) * 0.3,
		Perturbs: perturbs,
	}
	rightResult := d.puplCascade.RunDetector(*rightEye, imgParams, 0.0, true)

	if leftResult != nil {
		landmarks[0] = Point{X: float64(leftResult.Col), Y: float64(leftResult.Row)}
	}
	if rightResult != nil {
		landmarks[1] = Point{X: float64(rightResult.Col), Y: float64(rightResult.Row)}
	}

	// 从面部特征点级联检测鼻子
	if d.flpCascades != nil {
		for name, cascades := range d.flpCascades {
			if len(cascades) == 0 {
				continue
			}
			for _, flp := range cascades {
				if flp.PuplocCascade == nil {
					continue
				}
				lp := flp.PuplocCascade.GetLandmarkPoint(
					leftResult, rightResult, imgParams, perturbs,
					name >= "lp46",
				)
				if lp != nil {
					landmarks[2] = Point{X: float64(lp.Col), Y: float64(lp.Row)}
				}
			}
		}
	}

	return landmarks
}

func clamp(v, lo, hi int) int {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}
