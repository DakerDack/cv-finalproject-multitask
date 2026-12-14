# 第5组项目恢复说明

仓库：https://github.com/DakerDack/cv-finalproject-multitask

完整备份：https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/complete-backup-20261214

## 直接使用最终成果

下载 Release 中的 `CV_FinalDelivery_group05_20261214.zip`，解压即得到最终报告、PPT、真实演示视频、源码、冻结权重、65图预测和复测证据。组号5，课序号02，教师孙玉玺。

组员准备运行/优化时，另下载 `course_data_and_checkers.zip`，它与教师原始“数据和测试脚本.zip”内容完全相同。按源码README的 `--bundle` 指定下载文件；日常接手无需先恢复全部历史检查点。

最终权重 SHA256：`ed3fa02de9ceda5fcea0fb46994263e33e530754b32b10d6dbe8afbac5887aa4`。本次备份没有训练、调参或改变最终预测。

## 恢复完整历史工程

下载 `restore_backup.py` 和 `backup_manifest.json` 放在同一目录。使用 Python 3.10 及以上版本，无需额外安装库，无需 GitHub 登录。选择一个全新的恢复目录，例如：

```powershell
python restore_backup.py --manifest backup_manifest.json --target D:/CV_Project_Restored
```

该脚本按清单下载 GitHub Release 资产，核对完整文件 SHA256，再逐个核对压缩包内对象，按原路径恢复。相同内容在云端只存一份，恢复时生成各路径对应文件。不会覆盖内容不同的现有文件。`git clone` 本身不会下载 Release 里的模型和数据。

只恢复某部分，例如所有训练输出：

```powershell
python restore_backup.py --manifest backup_manifest.json --target D:/CV_Project_Restored --include outputs
```

只下载并验证全部备份，不生成工程副本：

```powershell
python restore_backup.py --manifest backup_manifest.json --target D:/CV_Backup_Check --verify-only
```

下载较慢时可加 `--workers 4` 并行传输；8路上限。默认遵循系统代理设置，也可用 `--proxy http://127.0.0.1:7890` 指定自己已配置的代理。并行时另为每路下载预留约0.5GB空间（旧大交接包一份约1.56GB）；不需要安装或更改系统代理。

恢复时保留原工程目录结构；历史配置中的原机器绝对路径是元数据，执行入口和最终包 README 以最新修复版为准。完整恢复需要约26GB以上空间，另为临时下载保留2GB；精确字节数见清单 `logical_bytes`。

## 清理边界

已直接清理的只有可重建的复测虚拟环境、第三方安装包/重复分片、失败下载缓存。依赖版本、官方下载URL、哈希清单及真实安装/复测记录仍在备份中。Python字节码缓存无需备份。其余原始数据、教师文件、历史源码、全部独立模型检查点、配置、日志、评估、图源和各版交付均纳入内容哈希清单。备份工具目录在仓库单独保存，避免递归备份自身。

GitHub是本次异地恢复来源。请保留仓库和Release，不要删除资产或将仓库注销；重要课程成果还可另存一份到个人移动硬盘。
