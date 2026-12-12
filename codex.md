# Project Rules
- 所有工程步骤与验收流程严格遵循根目录 `gem1.md`（及后续 `gem2.md`）。
- 所有数学公式、坐标系方向（T_cw / T_wc / T_{c,l}）、残差计算与单元测试严格遵循根目录 `orb_slam3公式.md`，不得擅自更改。
- 编译 ORB-SLAM3 必须使用 `-DORB_SLAM3_LOW_MEMORY_BUILD=ON -j1`，防止 VM 内存溢出。
- 每完成一个 Milestone 后必须停下并输出验收报告，等待人工批准后再进入下一个 Milestone。