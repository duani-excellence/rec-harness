# Franka Emika Panda 模型来源

上游为 Google DeepMind 的 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)。
`franka_emika_panda/` 逐文件来自提交 `526cc497b73413ecd990200b926be9357c6e6b26`，
该模型目录在 Git 中的 tree ID 为 `386f680ac533760a49cb91933345949ad186b4c7`。
见上游目录自带的 [Apache-2.0 许可证](franka_emika_panda/LICENSE)
和 [模型及网格来源说明](franka_emika_panda/README.md)。

Harness 加载官方 `scene.xml`，保留 `panda.xml`、原网格、碰撞、执行器和地面。
编译前通过 MuJoCo MjSpec 在 hand 坐标系添加一个测量 site，用于统一 TCP 定义。
