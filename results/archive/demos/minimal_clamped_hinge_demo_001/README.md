# Minimal Clamped Hinge Demo

最小测试：nx=24，固定端后一小段就是 hinge；关闭重力/热驱动；右侧 panel 有同样磁力矩。比较完整片、两侧梁孔洞、单中心连接点。

- solid_clamped_panel: [solid](solid_clamped_panel/best_viewer.html)
- side_rails_hinge_clamped_panel: [side_rails](side_rails_hinge_clamped_panel/best_viewer.html)
- single_center_neck_clamped_panel: [single_center_neck](single_center_neck_clamped_panel/best_viewer.html)

| variant | topology | holes | hinge local z range mm | total z range mm | hinge mean dz/index |
|---|---|---:|---:|---:|---:|
| solid_clamped_panel | solid | 0 | 0.606 | 3.322 | 0.000102784 |
| side_rails_hinge_clamped_panel | side_rails | 6 | 0.668 | 3.504 | 0.000115282 |
| single_center_neck_clamped_panel | single_center_neck | 8 | 0.843 | 3.732 | 0.000126751 |
