# CLAUDE.md — 华南理工大学 LLM 项目

## 强制 Skill 规则

以下规则优先级最高，违反即为失误：

### 🔴 红线：任何代码修改前必须先确认
- **禁止**在用户未明确同意的情况下对任何文件做任何修改
- 修改前**必须**：① 说明要改什么文件 ② 说明改什么内容 ③ 说明为什么 ④ 等用户回复"可以"或"改吧"
- 即使用户说"帮我修复这个"，也必须先描述修复方案，等确认后再动手
- **唯一的例外**：用户明确说"直接改不用问"的情况

### 遇到报错/异常行为
- **必须**先调用 `mattpocock-skills:diagnosing-bugs` 做系统性诊断
- 禁止逐个试错修 bug，必须先定位根因再动手

### 写新功能/新模块
- **必须**先调用 `mattpocock-skills:tdd` — 先写测试再写实现
- 禁止跳过测试直接写功能代码

### 代码改动完成后
- **必须**调用 `mattpocock-skills:code-review` 审查改动
- 审查范围：最近改动的所有文件

### 调研/搜索/查资料
- **必须**调用 `mattpocock-skills:research`，结果记录为 Markdown 文件保存到项目
- 禁止搜完直接用而不存档

### 设计模块接口/架构决策
- **必须**先调用 `mattpocock-skills:codebase-design`
- 禁止直接写代码跳过设计

## 项目环境

- 平台: Windows 11 Pro
- Python: conda env `ai`, PyTorch + CUDA
- GPU: RTX 4060 Laptop 8GB
- Shell: PowerShell / Git Bash

## 文件规则

- Windows GBK 编码：写 `requirements.txt`、`.json`、`.yaml` 等配置文件时必须用纯 ASCII 注释
- 模型路径使用项目内相对路径，禁止硬编码绝对路径
