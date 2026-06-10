// Package facecheck 提供人脸检测、居中判断与识别功能
package facecheck

import (
	"math"
)

// ---------- 基本数据类型 ----------

// Point 2D 坐标
type Point struct {
	X, Y float64
}

// BBox 人脸检测框
type BBox struct {
	X1, Y1, X2, Y2 int
}

func (b BBox) Width() int  { return b.X2 - b.X1 }
func (b BBox) Height() int { return b.Y2 - b.Y1 }

func (b BBox) Center() Point {
	return Point{
		X: float64(b.X1+b.X2) / 2,
		Y: float64(b.Y1+b.Y2) / 2,
	}
}

func (b BBox) Area() float64 {
	return float64(b.Width()) * float64(b.Height())
}

// ---------- 居中指标 ----------

// CenteringMetrics 人脸居中指标
type CenteringMetrics struct {
	OffsetX      float64 // 水平偏移比例
	OffsetY      float64 // 垂直偏移比例
	FaceAreaRato float64 // 人脸画面占比
	Yaw          float64 // 偏转角（度）
	Centered     bool    // 位置是否居中
	SizeOK       bool    // 画面占比是否合适
	Frontal      bool    // 是否正面
	Passed       bool    // 综合判断
}

// FaceResult 单张人脸的完整结果
type FaceResult struct {
	Index      int
	BBox       BBox
	DetScore   float64
	Embedding  []float64
	Identity   string
	Similarity float64
	Centering  CenteringMetrics
}

// ImageResult 一张图片的分析结果
type ImageResult struct {
	Path   string
	Width  int
	Height int
	Faces  []FaceResult
}

// Config 居中判断参数
type Config struct {
	CenterTol float64 // 偏移容忍度
	SizeMin   float64 // 人脸最小占比
	SizeMax   float64 // 人脸最大占比
	AngleMax  float64 // 最大偏转角
}

func DefaultConfig() Config {
	return Config{
		CenterTol: 0.20,
		SizeMin:   0.08,
		SizeMax:   0.70,
		AngleMax:  15,
	}
}

// ---------- 居中判断逻辑 ----------

const yawEyeFactor = 0.6

// CheckCentering 判断单张人脸是否居中。
// landmarks 顺序: [左眼, 右眼, 鼻子, 左嘴角, 右嘴角]
func CheckCentering(bbox BBox, landmarks []Point, imgW, imgH int, cfg Config) CenteringMetrics {
	faceCX := float64(bbox.X1+bbox.X2) / 2.0
	faceCY := float64(bbox.Y1+bbox.Y2) / 2.0
	imgCX := float64(imgW) / 2.0
	imgCY := float64(imgH) / 2.0

	offX := math.Abs(faceCX-imgCX) / float64(imgW)
	offY := math.Abs(faceCY-imgCY) / float64(imgH)
	centered := offX <= cfg.CenterTol && offY <= cfg.CenterTol

	ratio := bbox.Area() / float64(imgW*imgH)
	sizeOK := ratio >= cfg.SizeMin && ratio <= cfg.SizeMax

	yaw := 0.0
	frontal := true
	if len(landmarks) >= 3 {
		yaw = estimateYaw(landmarks)
		frontal = math.Abs(yaw) <= cfg.AngleMax
	}

	passed := centered && sizeOK && frontal

	return CenteringMetrics{
		OffsetX:      round(offX, 3),
		OffsetY:      round(offY, 3),
		FaceAreaRato: round(ratio, 3),
		Yaw:          round(yaw, 1),
		Centered:     centered,
		SizeOK:       sizeOK,
		Frontal:      frontal,
		Passed:       passed,
	}
}

func estimateYaw(landmarks []Point) float64 {
	leftEye, rightEye, nose := landmarks[0], landmarks[1], landmarks[2]
	eyeCX := (leftEye.X + rightEye.X) / 2.0
	eyeDist := math.Hypot(rightEye.X-leftEye.X, rightEye.Y-leftEye.Y)
	if eyeDist < 1 {
		return 90.0
	}
	dx := nose.X - eyeCX
	ratio := dx / (eyeDist * yawEyeFactor)
	ratio = math.Max(-1, math.Min(1, ratio))
	return math.Asin(ratio) * 180.0 / math.Pi
}

func round(v float64, dec int) float64 {
	pow := math.Pow(10, float64(dec))
	return math.Round(v*pow) / pow
}
