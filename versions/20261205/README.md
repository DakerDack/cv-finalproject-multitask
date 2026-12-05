# 2026-12-05 最终交付（停止训练）

单个共享YOLO11s三任务模型；完整117图验证：Macro-mAP **1.000000**，检测mAP50 **0.968044422**，前景mIoU **0.789335873**。验证集已用于开发，不能当作盲测；65图三份官方检查仅证明格式，隐藏精度UNKNOWN。

**本轮已停止全部训练，不再追求极限或补齐取消项。PPT、平台演示、新截图/录屏/视频由用户取消。** 25个已完成run及best/last独立验证保留；HSV、分割加权和rot90_seed44如实取消，不算负结果。身份与真实分工仍待定，当前包不是教师全项正式验收通过。

## 完整最终包

[下载最终交付ZIP](https://github.com/DakerDack/cv-finalproject-multitask/releases/download/final-20261205/CV_FinalProject_final_20261205.zip) · [全部附件](https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/final-20261205)

ZIP字节数：97336444；SHA256：`b2043d323a065560bb73cf6d464c8db2cac8d4ed8c2e164e1652b9a3dc460f3e`。

包含已冻结权重、同课程初始化、干净源码ZIP、24页Word/PDF、65图三份JSON、25run配置/日志/源码快照、验证原预测/真值/mask/PR与误例、逐页报告QA、原样checker日志与哈希清单。全部478文件的CRC和SHA已逐项核对；源包155成员，不含数据/权重/虚拟环境。

解压外层ZIP后，在该目录创建`source`并将`源码.zip`解压进去；`source`和`weights`同级。安装`source/requirements.txt`中的依赖，在`source`运行：

```powershell
python app.py --checkpoint ../weights/best_joint.pt
```

这是保留的可运行代码入口，本轮没有新增平台演示材料。包的实际复现使用新解压目录与已有依赖，不声称重新安装全新环境。若只需拉取源码，本目录`source/`即相同源码；权重请从附件下载到与其同级的`weights/`，其中`best_joint_20261205.pt`须保存为`best_joint.pt`。

课程原始数据和教师原件仍可从[12月2日完整资料附件](https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/handoff-20261202)取得，原附件不变。最终包遵守教师源码ZIP不含数据和权重的要求。本次新附件不是所有中间epoch权重的全磁盘镜像；新研究全部原始检查点仍在原工作区只读保留，公开包含最终权重、初始化及完整训练记录。

最终权重SHA256：`ed3fa02de9ceda5fcea0fb46994263e33e530754b32b10d6dbe8afbac5887aa4`。正式提交前需补真实组号、姓名学号、分工与命名并再次检查；不得编造。
