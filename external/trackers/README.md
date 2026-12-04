# CrossMOT 与 GMT 推理源码

本目录提供 MTMC Web 所调用的第三方推理代码。项目根目录的 README 说明权重放置位置。

- CrossMOT 来自 [DIVOTrack 的 CrossMOT 目录](https://github.com/shengyuhao/DIVOTrack/tree/1e097a6f31d34574109db85ff31ee502a31f3d8c/CrossMOT)，保留[上游 MIT 许可](CrossMOT_repro/CrossMOT/LICENSE)。本地适配跳过显式权重之外的初始化下载，使用 torchvision 的可变形卷积接口，并清理 Web 推理入口未使用的训练及评测导入。
- GMT 来自 [FoxCanned/GMT](https://github.com/FoxCanned/GMT/tree/2693799fe71d93da47e2887001c88d105a509fc9)，保留[上游 Apache 2.0 许可](GMT_repro/GMT/LICENSE)、[上游声明](GMT_repro/GMT/NOTICE)和所含第三方组件的许可。随附 Detectron2 的卷积实现针对 Windows 推理改用 torchvision 接口。

两套代码均保留作者的推理配置和身份关联实现。这里收录 Web 推理所用的源码和配置。完整的训练程序、评测工具及素材见各自上游。
