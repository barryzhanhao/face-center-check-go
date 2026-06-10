.PHONY: setup build run clean all

# 默认目标
all: setup build

# 下载依赖（Pigo 级联文件 + InsightFace 模型）
setup:
	@echo "📥 下载 Pigo 级联文件..."
	@mkdir -p assets/cascade
	@if [ ! -f assets/cascade/facefinder ]; then \
		curl -sL -o assets/cascade/facefinder \
			https://raw.githubusercontent.com/esimov/pigo/master/cascade/facefinder; \
		echo "   ✅ 级联文件已下载"; \
	else \
		echo "   ✅ 级联文件已存在"; \
	fi

	@echo "📥 下载 InsightFace ArcFace 模型..."
	@mkdir -p models
	@if [ ! -f models/w600k_r50.onnx ]; then \
		echo "   ⏳ 下载 w600k_r50.onnx (约 165MB)..."; \
		curl -sL -o models/w600k_r50.onnx \
			https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip; \
		echo "   ❌ 模型需要从 InsightFace 仓库手动下载"; \
		echo "   请参考: https://github.com/deepinsight/insightface/tree/master/python-package"; \
		echo "   或使用 Python 版自动下载后复制:"; \
		echo "   cp ~/.insightface/models/buffalo_l/w600k_r50.onnx models/"; \
	else \
		echo "   ✅ 模型已存在"; \
	fi

# 下载 ONNX Runtime 库
install-onnxruntime:
	@echo "📥 安装 ONNX Runtime (macOS)..."
	@if ! command -v brew &> /dev/null; then \
		echo "   ⚠️   请先安装 Homebrew: https://brew.sh"; \
		exit 1; \
	fi
	@if ! brew list onnxruntime &>/dev/null; then \
		brew install onnxruntime; \
		echo "   ✅ ONNX Runtime 已安装"; \
	else \
		echo "   ✅ ONNX Runtime 已存在"; \
	fi

# 构建
build:
	@echo "🔨 构建..."
	go build -o bin/face-check .
	@echo "   ✅ 构建完成: bin/face-check"

# 运行（不带识别）
run: build
	@echo "🏃 运行..."
	./bin/face-check -cascade assets/cascade/facefinder $(ARGS)

# 运行（带识别）
run-full: build install-onnxruntime
	@echo "🏃 运行（完整模式）..."
	./bin/face-check \
		-cascade assets/cascade/facefinder \
		-models models \
		$(ARGS)

# 测试
test:
	@echo "🧪 运行测试..."
	go test ./...

# 清理
clean:
	@echo "🧹 清理..."
	rm -rf bin/
	go clean
	@echo "   ✅ 已清理"

# 帮助
help:
	@echo "face-center-check (Go 版)"
	@echo ""
	@echo "用法:"
	@echo "  make setup        下载依赖（级联文件）"
	@echo "  make build        编译"
	@echo "  make run ARGS='photo.jpg'           运行（仅检测+居中）"
	@echo "  make run-full ARGS='--ref 张三 zhangsan.jpg photo.jpg -o out.jpg'  完整模式"
	@echo "  make install-onnxruntime  安装 ONNX Runtime 库"
	@echo "  make clean        清理"
	@echo ""
	@echo "首次使用: make setup build"
	@echo "需要识别: 先 make install-onnxruntime, 再下载 ArcFace 模型到 models/"
