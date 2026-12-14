# 历次训练检查点已归档

完整原文件与原路径保存在 https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/complete-backup-20261214

本目录保留实际配置、日志及指标。下载该Release的restore_backup.py与backup_manifest.json：

```powershell
python restore_backup.py --manifest backup_manifest.json --target D:/CV_History_Restored --include outputs
```

当前最终模型仍在artifacts/final_model_20261205_v2/best_joint.pt；未因清理改动训练结果。
