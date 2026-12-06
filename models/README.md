# Models

模型权重体积较大，不纳入 Git 仓库。

建议目录：

```text
models/
├── pretrained/
│   ├── yolo26n.pt
│   ├── yolo26l.pt
│   └── yolo11m.pt
└── checkpoints/
    └── detect/
```

- `pretrained/`：官方预训练模型或项目外部提供的初始化权重。
- `checkpoints/`：训练后归档的项目模型。

CLI 通过模型文件名自动搜索 `models/checkpoints` 和
`models/pretrained`。Web 后端默认使用 `yolo26l.pt`。
