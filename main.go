// face-center-check — 人脸检测 + 居中判断 + 识别（Go 版）
//
// 用法:
//
//	face-check [--ref NAME PATH ...] [options] <image>
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"os"
	"path/filepath"
	"strings"
	"time"

	facecheck "github.com/zhanhao/face-center-check/internal"
)

// ---------- CLI 参数 ----------

type CLIArgs struct {
	ImagePath string
	Refs      []string // pairs of name,path,name,path,...
	ModelDir  string
	Output    string
	Cascade   string

	CenterTol float64
	SizeMin   float64
	SizeMax   float64
	AngleMax  float64
	Threshold float64

	CPU      bool
	Verbose  bool
	JSONMode bool
}

func parseArgs() CLIArgs {
	args := CLIArgs{}

	// --ref 可以多次传入
	var refs arrayFlags
	flag.Var(&refs, "ref", "注册人脸: --ref 张浩=1.jpg (可多次)")

	output := flag.String("output", "", "输出标注图片路径")
	modelDir := flag.String("models", "", "ONNX 模型目录 (默认 ~/.insightface/models/buffalo_l)")
	cascade := flag.String("cascade", "", "Pigo 级联目录（包含 facefinder / puploc / lps/）")
	cpu := flag.Bool("cpu", true, "强制 CPU")
	verbose := flag.Bool("verbose", false, "显示详细输出")
	jsonMode := flag.Bool("json", false, "以 JSON 格式输出")

	centerTol := flag.Float64("center-tol", 0.20, "偏移容忍度 (0~1)")
	sizeMin := flag.Float64("size-min", 0.08, "人脸最小画面占比")
	sizeMax := flag.Float64("size-max", 0.70, "人脸最大画面占比")
	angleMax := flag.Float64("angle-max", 15, "最大偏转角 (度)")
	threshold := flag.Float64("threshold", 0.22, "识别阈值")

	flag.Usage = func() {
		fmt.Fprintf(os.Stderr, "用法: face-check [选项] <图片路径>\n\n")
		fmt.Fprintf(os.Stderr, "选项:\n")
		flag.PrintDefaults()
		fmt.Fprintf(os.Stderr, "\n示例:\n")
		fmt.Fprintf(os.Stderr, "  face-check photo.jpg\n")
		fmt.Fprintf(os.Stderr, "  face-check --ref 张浩=zhanghao.jpg photo.jpg -o output.jpg\n")
		fmt.Fprintf(os.Stderr, "  face-check --ref 张浩=1.jpg photo.jpg --json\n")
	}

	flag.Parse()

	if flag.NArg() < 1 {
		flag.Usage()
		os.Exit(1)
	}

	args.ImagePath = flag.Arg(0)
	args.Refs = refs
	args.ModelDir = *modelDir
	args.Output = *output
	args.Cascade = *cascade
	args.CenterTol = *centerTol
	args.SizeMin = *sizeMin
	args.SizeMax = *sizeMax
	args.AngleMax = *angleMax
	args.Threshold = *threshold
	args.CPU = *cpu
	args.Verbose = *verbose
	args.JSONMode = *jsonMode
	return args
}

// 支持多次 --ref 的 flag
type arrayFlags []string

func (a *arrayFlags) String() string {
	return strings.Join(*a, ",")
}

func (a *arrayFlags) Set(value string) error {
	*a = append(*a, value)
	return nil
}

// ---------- 主逻辑 ----------

func main() {
	args := parseArgs()
	start := time.Now()

	// --- 检查图片 ---
	if _, err := os.Stat(args.ImagePath); os.IsNotExist(err) {
		fmt.Fprintf(os.Stderr, "❌ 图片不存在: %s\n", args.ImagePath)
		os.Exit(1)
	}

	// --- 加载检测器 ---
	var cascadeDir string
	if args.Cascade != "" {
		cascadeDir = args.Cascade
	} else {
		// 尝试自动查找
		candidates := []string{
			"assets/cascade",
			filepath.Join(os.Getenv("HOME"), ".face-check/cascade"),
		}
		for _, dir := range candidates {
			if _, err := os.Stat(filepath.Join(dir, "facefinder")); err == nil {
				cascadeDir = dir
				break
			}
		}
	}
	if cascadeDir == "" {
		fmt.Fprintf(os.Stderr, "❌ 未找到 Pigo 级联文件。请先运行: make setup\n")
		os.Exit(1)
	}

	detector, err := facecheck.NewPigoDetector(cascadeDir)
	if err != nil {
		fmt.Fprintf(os.Stderr, "❌ 初始化检测器: %v\n", err)
		os.Exit(1)
	}

	// --- 加载图片 ---
	imgFile, err := os.Open(args.ImagePath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "❌ 打开图片: %v\n", err)
		os.Exit(1)
	}
	defer imgFile.Close()

	img, _, err := image.Decode(imgFile)
	if err != nil {
		fmt.Fprintf(os.Stderr, "❌ 解码图片: %v\n", err)
		os.Exit(1)
	}
	bounds := img.Bounds()
	imgW := bounds.Dx()
	imgH := bounds.Dy()

	// --- 检测 ---
	faces, err := detector.Detect(img)
	if err != nil {
		fmt.Fprintf(os.Stderr, "❌ 人脸检测失败: %v\n", err)
		os.Exit(1)
	}

	// --- 居中判断 ---
	cfg := facecheck.DefaultConfig()
	cfg.CenterTol = args.CenterTol
	cfg.SizeMin = args.SizeMin
	cfg.SizeMax = args.SizeMax
	cfg.AngleMax = args.AngleMax

	for i := range faces {
		faces[i].Centering = facecheck.CheckCentering(faces[i].BBox, nil, imgW, imgH, cfg)
	}

	// --- 识别（如果有 ONNX 模型 + 注册人脸）---
	knownFaces := make(map[string][]float64)
	if args.ModelDir == "" {
		args.ModelDir = filepath.Join(os.Getenv("HOME"), ".insightface/models/buffalo_l")
	}

	modelPath := filepath.Join(args.ModelDir, "w600k_r50.onnx")
	hasModel := false
	if _, err := os.Stat(modelPath); err == nil {
		hasModel = true
	}

		if hasModel && len(args.Refs) >= 1 {
			recognizer, err := facecheck.NewArcFaceRecognizer(modelPath)
			if err != nil {
				fmt.Fprintf(os.Stderr, "⚠️  识别初始化失败（不阻塞）: %v\n", err)
			} else {
				// 注册人脸（格式: --ref 姓名=图片路径）
				for _, ref := range args.Refs {
					parts := strings.SplitN(ref, "=", 2)
					if len(parts) != 2 {
						fmt.Fprintf(os.Stderr, "⚠️  跳过无效格式: %s (应为 姓名=图片路径)\n", ref)
						continue
					}
					name := strings.TrimSpace(parts[0])
					refPath := strings.TrimSpace(parts[1])
					if name == "" || refPath == "" {
						fmt.Fprintf(os.Stderr, "⚠️  跳过无效格式: %s\n", ref)
						continue
					}
					refImg, err := loadImage(refPath)
					if err != nil {
						fmt.Fprintf(os.Stderr, "⚠️  注册图片加载失败: %s (%v)\n", refPath, err)
						continue
					}
					refFaces, err := detector.Detect(refImg)
					if err != nil || len(refFaces) == 0 {
						fmt.Fprintf(os.Stderr, "⚠️  注册图片未检测到人脸: %s\n", refPath)
						continue
					}
					largest := refFaces[0]
					for _, f := range refFaces[1:] {
						if f.BBox.Area() > largest.BBox.Area() {
							largest = f
						}
					}
					emb, err := recognizer.Extract(refImg, largest.BBox, nil)
					if err != nil {
						fmt.Fprintf(os.Stderr, "⚠️  注册特征提取失败: %s (%v)\n", name, err)
						continue
					}
					knownFaces[name] = emb
					fmt.Fprintf(os.Stderr, "📋 注册: %s\n", name)
				}

				// 识别每张检测到的人脸
				for i := range faces {
					if len(knownFaces) == 0 {
						break
					}
					emb, err := recognizer.Extract(img, faces[i].BBox, nil)
					if err != nil {
						fmt.Fprintf(os.Stderr, "⚠️  特征提取失败: %v\n", err)
						continue
					}
					faces[i].Embedding = emb

					bestName := "unknown"
					bestSim := -1.0
					for name, refEmb := range knownFaces {
						sim, _ := recognizer.Compare(emb, refEmb)
						if sim > bestSim {
							bestSim = sim
							bestName = name
						}
					}
					if bestSim >= args.Threshold {
						faces[i].Identity = bestName
						faces[i].Similarity = bestSim
					} else {
						faces[i].Identity = "unknown"
						faces[i].Similarity = bestSim
					}
				}

				recognizer.Close()
			}
		} else if len(args.Refs) >= 1 {
			if !hasModel {
				fmt.Fprintf(os.Stderr, "⚠️  未找到 ArcFace 模型 (%s)，跳过识别\n", modelPath)
			}
		}

	// --- 构建结果 ---
	result := &facecheck.ImageResult{
		Path:   args.ImagePath,
		Width:  imgW,
		Height: imgH,
		Faces:  faces,
	}

	elapsed := time.Since(start)

	// --- 输出 ---
	if args.JSONMode {
		printJSON(result, elapsed)
	} else {
		printHuman(result, elapsed, args.Verbose)
	}

	// --- 保存标注图 ---
	if args.Output != "" {
		err := facecheck.DrawResults(result, args.Output)
		if err != nil {
			fmt.Fprintf(os.Stderr, "⚠️  保存标注图失败: %v\n", err)
		} else {
			fmt.Fprintf(os.Stderr, "💾 标注图已保存: %s\n", args.Output)
		}
	}

	// 统计
	total := len(result.Faces)
	passed := 0
	recognized := 0
	for _, f := range result.Faces {
		if f.Centering.Passed {
			passed++
		}
		if f.Identity != "unknown" {
			recognized++
		}
	}
	fmt.Fprintf(os.Stderr, "\n📊 总计: %d 人脸 | 居中合格: %d | 识别: %d | 耗时: %v\n",
		total, passed, recognized, elapsed)
}

// ---------- 输出格式 ----------

func printHuman(r *facecheck.ImageResult, elapsed time.Duration, verbose bool) {
	fmt.Printf("\n📷 %s  (%dx%d)\n", r.Path, r.Width, r.Height)
	fmt.Printf("   检测到 %d 张人脸\n\n", len(r.Faces))

	for _, f := range r.Faces {
		cm := f.Centering
		tag := "✅"
		if !cm.Passed {
			tag = "❌"
		}
		name := f.Identity
		if name == "" || name == "unknown" {
			name = "unknown"
		}
		fmt.Printf("  [%d] %s  %s (sim=%.3f)  score=%.3f\n",
			f.Index, tag, name, f.Similarity, f.DetScore)
		fmt.Printf("         bbox=(%d,%d %d,%d)\n",
			f.BBox.X1, f.BBox.Y1, f.BBox.X2, f.BBox.Y2)
		fmt.Printf("         偏移=(%.2f,%.2f)  占比=%.3f  yaw=%.1f°\n",
			cm.OffsetX, cm.OffsetY, cm.FaceAreaRato, cm.Yaw)
		if verbose && len(f.Embedding) > 0 {
			fmt.Printf("         向量=[%.4f, %.4f, %.4f, %.4f, %.4f ...]\n",
				f.Embedding[0], f.Embedding[1], f.Embedding[2], f.Embedding[3], f.Embedding[4])
		}
	}
}

func printJSON(r *facecheck.ImageResult, elapsed time.Duration) {
	type jsonFace struct {
		Index      int     `json:"index"`
		BBox       []int   `json:"bbox"`
		DetScore   float64 `json:"det_score"`
		Identity   string  `json:"identity"`
		Similarity float64 `json:"similarity"`
		OffsetX    float64 `json:"offset_x"`
		OffsetY    float64 `json:"offset_y"`
		FaceRatio  float64 `json:"face_ratio"`
		Yaw        float64 `json:"yaw"`
		Centered   bool    `json:"centered"`
		Frontal    bool    `json:"frontal"`
		Passed     bool    `json:"passed"`
	}

	faces := make([]jsonFace, 0, len(r.Faces))
	for _, f := range r.Faces {
		faces = append(faces, jsonFace{
			Index:      f.Index,
			BBox:       []int{f.BBox.X1, f.BBox.Y1, f.BBox.X2, f.BBox.Y2},
			DetScore:   f.DetScore,
			Identity:   f.Identity,
			Similarity: f.Similarity,
			OffsetX:    f.Centering.OffsetX,
			OffsetY:    f.Centering.OffsetY,
			FaceRatio:  f.Centering.FaceAreaRato,
			Yaw:        f.Centering.Yaw,
			Centered:   f.Centering.Centered,
			Frontal:    f.Centering.Frontal,
			Passed:     f.Centering.Passed,
		})
	}

	out := struct {
		Path   string     `json:"path"`
		Width  int        `json:"width"`
		Height int        `json:"height"`
		Faces  []jsonFace `json:"faces"`
		FPS    float64    `json:"fps"`
	}{
		Path:   r.Path,
		Width:  r.Width,
		Height: r.Height,
		Faces:  faces,
		FPS:    float64(len(r.Faces)) / elapsed.Seconds(),
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	enc.Encode(out)
}

// ---------- 工具 ----------

func loadImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	return img, err
}
