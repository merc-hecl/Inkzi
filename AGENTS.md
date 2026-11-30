# Development Constraints

- Write Git commit messages in English.
- Follow the Conventional Commits specification for all Git commit messages.
- Do not write tests for any change unless the user explicitly asks for them.

## 实验归档

- 以北京时间的实验启动日期归档。同一天启动的实验共用 `out/YYYY-MM-DD/`，每个实验在其下使用独立子目录，保存该次的配置、训练日志、权重、评估与样张。
- 跨日续训或补评继续写入原实验目录，在研究日记中注明实际完成日期。后续实验直接引用已有数据、缓存、词表和基线的归档路径。
- 在根目录的 `progess.md` 按日记录研究问题、实验结果和方案取舍。将用于说明结论的静态样张放入 `docs/samples/YYYY-MM-DD/` 随日记提交，使用仓库相对链接。对照图注明选样方式和各列含义。
- 完整预测、交互式 HTML、训练日志、权重、缓存和原始数据继续在本地归档。日记以行内代码标注本地归档目录，公开链接指向仓库内文件或公开来源。
