# 基于 Transformers 的代码自动补全服务

一个完整的代码自动补全系统，使用 GPT-2 小模型 (distilgpt2) 提供代码补全功能。

## 项目结构

```
Ai-Transformers/
├── backend/
│   ├── main.py          # 主入口文件
│   ├── api.py           # FastAPI API 层
│   ├── schemas.py       # Pydantic 数据模型
│   ├── model_service.py # GPT-2 模型服务
│   ├── vocab_manager.py # 词汇表管理模块
│   ├── cache_layer.py   # LRU 缓存层
│   └── requirements.txt # Python 依赖
├── frontend/
│   └── index.html       # Monaco Editor 前端界面
└── README.md
```

## 功能特性

### 1. 模型服务 (Model Service)
- 加载 DistilGPT-2 轻量级 GPT-2 模型
- 支持自定义生成长度、温度、top-p、top-k 参数
- 自动使用 CUDA（如果可用）或 CPU

### 2. 词汇表管理 (Vocab Manager)
- 内置 Python、JavaScript、Java 三种语言的关键词
- 支持添加/删除自定义关键词
- 支持创建和删除语言类型
- 数据持久化到 vocab.json

### 3. 缓存层 (Cache Layer)
- LRU 缓存（默认 1000 条）
- MD5 哈希键生成
- 缓存命中率统计
- 支持手动清空缓存

### 4. API 接口
- `POST /api/completions` - 获取代码补全
- `GET /api/vocab/{language}` - 获取词汇表
- `POST /api/vocab/add` - 添加关键词
- `POST /api/vocab/remove` - 删除关键词
- `GET /api/languages` - 获取支持的语言列表
- `GET /api/cache/stats` - 获取缓存统计
- `POST /api/cache/clear` - 清空缓存
- `GET /api/health` - 健康检查

### 5. 前端功能
- Monaco Editor 代码编辑器
- 支持 Python/JavaScript/Java 语法高亮
- Ctrl+Space 触发补全
- 可调节生成参数（长度、温度）
- 实时显示缓存统计
- 词汇表可视化管理

## 快速开始

### 安装依赖

```bash
cd backend
pip install -r requirements.txt
```

### 启动服务

```bash
cd backend
python main.py
```

服务启动后访问：
- 前端界面: http://localhost:8000/
- API 文档: http://localhost:8000/docs

## 使用示例

### 1. 获取代码补全

```bash
curl -X POST "http://localhost:8000/api/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "context": "def fibonacci(n):\n    ",
    "max_length": 50,
    "temperature": 0.7,
    "num_return_sequences": 3
  }'
```

### 2. 添加自定义关键词

```bash
curl -X POST "http://localhost:8000/api/vocab/add" \
  -H "Content-Type: application/json" \
  -d '{
    "language": "python",
    "keyword": "my_custom_function"
  }'
```

### 3. 查看缓存统计

```bash
curl "http://localhost:8000/api/cache/stats"
```

## 技术栈

### 后端
- **FastAPI** - 现代、高性能的 Web 框架
- **Transformers** - Hugging Face 模型库
- **PyTorch** - 深度学习框架
- **cachetools** - LRU 缓存实现

### 前端
- **Monaco Editor** - VS Code 同款编辑器
- 纯 HTML/JavaScript，无需构建

## 性能优化

1. **模型推理加速**
   - 使用 DistilGPT-2 (比 GPT-2 小 50%)
   - GPU 自动检测和使用
   - torch.no_grad() 禁用梯度计算

2. **缓存优化**
   - LRU 缓存策略
   - 基于内容的哈希键
   - 可配置缓存大小

3. **生成参数可调**
   - 温度控制随机性
   - top-k/top-p 采样
   - 灵活的生成长度控制
