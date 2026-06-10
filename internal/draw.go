package facecheck

import (
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/jpeg"
	"os"
	"strings"
)

// ---------- 图像标注 ----------

var (
	green = color.RGBA{0, 200, 0, 255}
	red   = color.RGBA{220, 0, 0, 255}
	blue  = color.RGBA{255, 180, 0, 180}
	gray  = color.RGBA{200, 200, 200, 180}
)

// DrawResults 将分析结果绘制到图片上，保存为 JPEG。
func DrawResults(result *ImageResult, outputPath string) error {
	f, err := os.Open(result.Path)
	if err != nil {
		return fmt.Errorf("打开图片: %w", err)
	}
	defer f.Close()

	src, _, err := image.Decode(f)
	if err != nil {
		return fmt.Errorf("解码图片: %w", err)
	}

	bounds := src.Bounds()
	canvas := image.NewRGBA(bounds)
	draw.Draw(canvas, bounds, src, bounds.Min, draw.Src)

	// 画面中心十字
	cx, cy := result.Width/2, result.Height/2
	drawLine(canvas, cx-30, cy, cx+30, cy, gray)
	drawLine(canvas, cx, cy-30, cx, cy+30, gray)

	for _, face := range result.Faces {
		passed := face.Centering.Passed
		boxColor := green
		if !passed {
			boxColor = red
		}

		// 检测框
		drawRect(canvas, face.BBox.X1, face.BBox.Y1, face.BBox.X2, face.BBox.Y2, boxColor)

		// 人脸中心到画面中心的连线
		fcx := (face.BBox.X1 + face.BBox.X2) / 2
		fcy := (face.BBox.Y1 + face.BBox.Y2) / 2
		drawLine(canvas, cx, cy, fcx, fcy, blue)

		// 标签
		label := face.Identity
		if label == "" || label == "unknown" {
			label = fmt.Sprintf("Face#%d", face.Index)
		}
		if !passed {
			var reasons []string
			if !face.Centering.Centered {
				reasons = append(reasons, fmt.Sprintf("偏移(%.2f,%.2f)", face.Centering.OffsetX, face.Centering.OffsetY))
			}
			if !face.Centering.SizeOK {
				reasons = append(reasons, fmt.Sprintf("占比%.3f", face.Centering.FaceAreaRato))
			}
			if !face.Centering.Frontal {
				reasons = append(reasons, fmt.Sprintf("偏头%.0f°", face.Centering.Yaw))
			}
			if len(reasons) > 0 {
				label += " ❌ " + strings.Join(reasons, " ")
			}
		} else {
			label += " ✅"
		}
		drawText(canvas, face.BBox.X1, face.BBox.Y1-8, label, boxColor)
	}

	out, err := os.Create(outputPath)
	if err != nil {
		return fmt.Errorf("创建输出文件: %w", err)
	}
	defer out.Close()

	return jpeg.Encode(out, canvas, &jpeg.Options{Quality: 92})
}

// ---------- 绘图工具 ----------

func drawRect(img *image.RGBA, x1, y1, x2, y2 int, c color.Color) {
	for x := x1; x <= x2; x++ {
		img.Set(x, y1, c)
		img.Set(x, y2, c)
	}
	for y := y1; y <= y2; y++ {
		img.Set(x1, y, c)
		img.Set(x2, y, c)
	}
}

func drawLine(img *image.RGBA, x1, y1, x2, y2 int, c color.Color) {
	dx := x2 - x1
	dy := y2 - y1
	if abs(dx) > abs(dy) {
		if x1 > x2 {
			x1, x2 = x2, x1
			y1, y2 = y2, y1
		}
		for x := x1; x <= x2; x++ {
			t := float64(x-x1) / float64(x2-x1+1)
			y := y1 + int(float64(dy)*t+0.5)
			if y >= 0 && y < img.Bounds().Dy() {
				img.Set(x, y, c)
			}
		}
	} else {
		if y1 > y2 {
			x1, x2 = x2, x1
			y1, y2 = y2, y1
		}
		for y := y1; y <= y2; y++ {
			t := float64(y-y1) / float64(y2-y1+1)
			x := x1 + int(float64(dx)*t+0.5)
			if x >= 0 && x < img.Bounds().Dx() {
				img.Set(x, y, c)
			}
		}
	}
}

func drawText(img *image.RGBA, x, y int, text string, c color.Color) {
	if y < 0 {
		return
	}
	// 黑色衬底
	bgColor := color.RGBA{0, 0, 0, 200}
	textW := len(text) * 7
	textH := 13
	for by := y - textH; by <= y+2; by++ {
		for bx := x - 2; bx <= x+textW+2; bx++ {
			if bx >= 0 && bx < img.Bounds().Dx() && by >= 0 && by < img.Bounds().Dy() {
				img.Set(bx, by, bgColor)
			}
		}
	}
	// 简易像素字体（仅限 ASCII）
	font := simpleFont7x13
	for i, ch := range text {
		if ch >= 32 && ch <= 126 {
			for row := 0; row < 13; row++ {
				if row < len(font[ch-32]) {
					pixels := font[ch-32][row]
					for col := 0; col < 7; col++ {
						if pixels&(1<<uint(6-col)) != 0 {
							px := x + i*7 + col
							py := y - 13 + row
							if px >= 0 && px < img.Bounds().Dx() && py >= 0 && py < img.Bounds().Dy() {
								img.Set(px, py, c)
							}
						}
					}
				}
			}
		}
	}
}

func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}

// 简易 7x13 像素字体（仅常用 ASCII 字符）
var simpleFont7x13 [95][13]uint8

func init() {
	// 使用 basic ASCII 字体，字符宽7像素高13像素
	// 空格 (32)
	simpleFont7x13[0] = [13]uint8{
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	}
	// 数字和字母的简单表示 - 仅为常见字符
	// 0 (48)
	simpleFont7x13[16] = [13]uint8{
		0x00, 0x1C, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x22, 0x1C, 0x00, 0x00,
	}
	// 1
	simpleFont7x13[17] = [13]uint8{
		0x00, 0x08, 0x0C, 0x0A, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x1C, 0x00, 0x00,
	}
	// 2
	simpleFont7x13[18] = [13]uint8{
		0x00, 0x1C, 0x22, 0x20, 0x10, 0x08, 0x04, 0x02, 0x02, 0x02, 0x3E, 0x00, 0x00,
	}
	// 3
	simpleFont7x13[19] = [13]uint8{
		0x00, 0x1C, 0x22, 0x20, 0x20, 0x18, 0x20, 0x20, 0x20, 0x22, 0x1C, 0x00, 0x00,
	}
	// 4
	simpleFont7x13[20] = [13]uint8{
		0x00, 0x10, 0x18, 0x14, 0x14, 0x12, 0x3E, 0x10, 0x10, 0x10, 0x10, 0x00, 0x00,
	}
	// 5
	simpleFont7x13[21] = [13]uint8{
		0x00, 0x3E, 0x02, 0x02, 0x1E, 0x20, 0x20, 0x20, 0x20, 0x22, 0x1C, 0x00, 0x00,
	}
	// 6
	simpleFont7x13[22] = [13]uint8{
		0x00, 0x18, 0x04, 0x02, 0x1E, 0x22, 0x22, 0x22, 0x22, 0x22, 0x1C, 0x00, 0x00,
	}
	// 7
	simpleFont7x13[23] = [13]uint8{
		0x00, 0x3E, 0x20, 0x10, 0x08, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x00,
	}
	// 8
	simpleFont7x13[24] = [13]uint8{
		0x00, 0x1C, 0x22, 0x22, 0x22, 0x1C, 0x22, 0x22, 0x22, 0x22, 0x1C, 0x00, 0x00,
	}
	// 9
	simpleFont7x13[25] = [13]uint8{
		0x00, 0x1C, 0x22, 0x22, 0x22, 0x3C, 0x20, 0x20, 0x20, 0x10, 0x0C, 0x00, 0x00,
	}
	// A (65) - 索引 33
	simpleFont7x13[33] = [13]uint8{
		0x00, 0x08, 0x14, 0x14, 0x22, 0x22, 0x3E, 0x22, 0x22, 0x22, 0x22, 0x00, 0x00,
	}
	// 用 A 填充其他大写字母作为 fallback
	for i := 34; i <= 58; i++ {
		simpleFont7x13[i] = simpleFont7x13[33]
	}
	// a (97) - 索引 65
	simpleFont7x13[65] = [13]uint8{
		0x00, 0x00, 0x00, 0x1C, 0x20, 0x3C, 0x22, 0x22, 0x3C, 0x00, 0x00, 0x00, 0x00,
	}
	// 用 a 填充其他小写字母作为 fallback
	for i := 66; i <= 90; i++ {
		simpleFont7x13[i] = simpleFont7x13[65]
	}
	// % (37)
	simpleFont7x13[5] = [13]uint8{
		0x00, 0x22, 0x12, 0x14, 0x08, 0x04, 0x0A, 0x12, 0x22, 0x00, 0x00, 0x00, 0x00,
	}
	// . (46)
	simpleFont7x13[14] = [13]uint8{
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00, 0x00,
	}
	// - (45)
	simpleFont7x13[13] = [13]uint8{
		0x00, 0x00, 0x00, 0x00, 0x00, 0x3E, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
	}
	// fill remaining with simple boxes
	for i := range simpleFont7x13 {
		if simpleFont7x13[i] == [13]uint8{} {
			simpleFont7x13[i] = [13]uint8{
				0x7E, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x42, 0x7E, 0x00, 0x00,
			}
		}
	}
}
