"""Hard baseline geometry, CPU/tensor parity, spawning and checkpoint contracts."""
from contextlib import redirect_stdout
from dataclasses import replace
import io
from itertools import product
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from tshape_mjwarp.checkpoint import loaded, read
from tshape_mjwarp.config import ROOT, environment_config, SimulationConfig, training_config
from tshape_mjwarp.environment import BatchedEnvironment
from tshape_mjwarp.evaluation import evaluate
from tshape_mjwarp.reference.envs.tshape_env import TShapeParallelEnv
from tshape_mjwarp.trainer import train
from tshape_mjwarp.training_config import MAPPOConfig
from tshape_mjwarp.validation import validate


class HardTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg = environment_config(ROOT/"configs/hard.yaml")
        self.sim = SimulationConfig(backend="reference", device="cpu", num_envs=3)

    def env(self, **overrides):
        env = BatchedEnvironment(replace(self.cfg, **overrides), self.sim)
        self.addCleanup(env.close)
        return env

    def test_geometry_physics_and_training_defaults(self):
        env = self.env()
        medium = BatchedEnvironment(environment_config(num_agents=8), self.sim)
        self.addCleanup(medium.close)
        self.assertEqual(env.config.task_id, "hard_v1")
        self.assertEqual(env.dimensions, dict(observation_size=60, state_size=59, action_size=2, num_agents=8))
        a, b = env.oracle, medium.oracle
        self.assertEqual(a.control_dt, .05)
        self.assertEqual(self.cfg.max_steps*a.control_dt, 50.)
        for door, center in zip(a.doorways, (-.415, .415)):
            self.assertAlmostEqual((door.x_min+door.x_max)/2, center)
            self.assertAlmostEqual(door.x_max-door.x_min, .03)
            self.assertAlmostEqual(door.y_max-door.y_min, .5)
        self.assertAlmostEqual(a.doorways[1].x_min-a.doorways[0].x_max, .8)
        for field in ("dof_damping", "dof_frictionloss", "actuator_ctrlrange", "body_mass", "geom_friction"):
            actual, expected = getattr(a.model, field), getattr(b.model, field)
            if field == "geom_friction":
                actual, expected = actual[a.object_geom_ids], expected[b.object_geom_ids]
            np.testing.assert_array_equal(actual, expected)
        sim, learning = training_config(ROOT/"configs/training_hard.yaml")
        self.assertEqual(sim.num_envs*learning.rollout_steps, 1024)
        self.assertEqual(learning.eval_interval_steps, 50000)
        self.assertEqual(learning.video_interval_evaluations, 5)

    def test_features_route_and_short_trajectory_match_cpu_oracle(self):
        env = self.env()
        ref = TShapeParallelEnv(self.cfg.to_dict())
        self.addCleanup(ref.close)
        ref.reset()
        ref.physics.data.qpos[:] = env.physics.qpos[0].numpy()
        mujoco.mj_forward(ref.physics.model, ref.physics.data)
        np.testing.assert_allclose(env.observations[0], np.stack(list(ref._observations().values())), atol=1e-6)
        np.testing.assert_allclose(env.states[0], ref.state(), atol=1e-6)
        points = torch.tensor(np.random.default_rng(42).uniform(-2.8, 2.8, (100, 2)), dtype=torch.float32)
        expected = [env.oracle.doorway.route_distance(p.numpy(), self.cfg.goal_center) for p in points]
        np.testing.assert_allclose(env.task.distance(points), expected, atol=2e-6)
        self.assertAlmostEqual(env.task.distance(torch.tensor([[-1.9, 0.]])).item(), 3.8, places=6)
        result = validate(self.cfg, self.sim, steps=3)
        self.assertTrue(result["passed"], result)

    def test_route_considers_both_staggered_doors_and_boundary_continuity(self):
        root = ET.parse(self.cfg.resolved_model_path).getroot()
        for side, center, half in (("lower", -1.175, 1.925), ("upper", 2.175, .925)):
            g = root.find(f".//geom[@name='obstacle_1_{side}']")
            g.set("pos", f".415 {center} .25")
            g.set("size", f".015 {half} .25")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"staggered.xml"
            ET.ElementTree(root).write(path)
            env = self.env(model_path=str(path), goal_center=(1.9, 1.))
            expected = 2*np.hypot(1.5, .25)+np.hypot(.8, .5)
            self.assertAlmostEqual(env.task.distance(torch.tensor([[-1.9, 0.]])).item(), expected, places=6)
            for door in env.oracle.doorways:
                for x in (door.x_min, door.x_max):
                    for y in (door.y_min, (door.y_min+door.y_max)/2, door.y_max):
                        points = torch.tensor([[x-1e-6, y], [x+1e-6, y]])
                        actual = env.task.distance(points)
                        cpu = [env.oracle.doorway.route_distance(p.numpy(), (1.9, 1.)) for p in points]
                        np.testing.assert_allclose(actual, cpu, atol=2e-6)
                        self.assertLess(abs(actual[0]-actual[1]), 4e-6)

    def test_spawn_all_flags_is_safe_reproducible_and_masked(self):
        for agents, xy, yaw in product((False, True), repeat=3):
            with self.subTest(agents=agents, xy=xy, yaw=yaw):
                overrides = dict(randomize_agents=agents, randomize_object_position=xy,
                                 randomize_object_orientation=yaw)
                a, b = self.env(**overrides), self.env(**overrides)
                torch.testing.assert_close(a.physics.qpos, b.physics.qpos)
                q, rng = a.physics.qpos.clone(), a.sampler.rng.clone()
                a.reset(torch.tensor([True, False, False]))
                torch.testing.assert_close(a.physics.qpos[1:], q[1:])
                torch.testing.assert_close(a.sampler.rng[1:], rng[1:])
                corners = a.task.geometry(a.physics.qpos, a.physics.qvel)[-1]
                self.assertTrue((corners[..., 0].amax(1) < a.oracle.doorways[0].x_min).all())
                for world in a.physics.worlds:
                    self.assertTrue(world.diagnostics()["stable"])
                    self.assertFalse(any(c.dist < -1e-9 for c in world.data.contact[:world.data.ncon]))

    def test_reward_matches_cpu_formula_without_orientation_or_milestone_bonus(self):
        from tshape_mjwarp.reference.envs.rewards import team_reward
        env = self.env(orientation_weight=10.)
        previous = torch.tensor([3.8, 2., 1., 1.])
        distance = torch.tensor([3.7, 2., .8, 1.])
        success = torch.tensor([False, False, True, True])
        failed = torch.tensor([False, False, False, True])
        actual, parts = env.task.reward(previous, distance, success, failed)
        for i in range(4):
            expected, cpu_parts = team_reward(float(previous[i]), float(distance[i]), 1.2,
                                              bool(success[i]), bool(failed[i]), env.config)
            self.assertAlmostEqual(actual[i].item(), expected, places=5)
            self.assertEqual(cpu_parts["orientation"], 0.)
        self.assertEqual(parts[1, 2].item(), 0.)

    def test_only_full_final_crossing_succeeds_and_failure_wins(self):
        env = self.env(max_steps=1)
        q = env.physics.qpos.clone()
        q[:, env.task.object_qpos[:2]] = torch.tensor([[0., 0.], [.8, 0.], [1.2, 0.]])-env.task.object_origin
        q[:, env.task.object_qpos[2]] = torch.tensor([0., torch.pi/2, torch.pi/2])
        env.physics.reset(torch.ones(3, dtype=torch.bool), q)
        _, _, reward, term, trunc, info = env.step(torch.zeros(3, 8, 2))
        self.assertEqual(info["stable"].tolist(), [True, True, True])
        self.assertEqual(info["doorways_crossed"].tolist(), [1, 1, 2])
        self.assertEqual(info["success"].tolist(), [False, False, True])
        self.assertEqual(term.tolist(), [False, False, True])
        self.assertEqual(trunc.tolist(), [True, True, False])
        self.assertEqual(info["reward_components"][:, 2].tolist(), [0., 0., 20.])
        self.assertEqual(info["doorway_clearances_m"].shape, (3, 2))
        env.reset()
        q = env.physics.qpos.clone()
        q[:, env.task.object_qpos[:2]] = torch.tensor([1.2, 0.])-env.task.object_origin
        q[:, env.task.object_qpos[2]] = torch.pi/2
        env.physics.reset(torch.ones(3, dtype=torch.bool), q)
        env.physics.worlds[0].data.qvel[env.oracle.object_dofs[0]] = 6.
        _, _, reward, term, _, info = env.step(torch.zeros(3, 8, 2))
        self.assertFalse(info["success"][0])
        self.assertTrue(term[0])
        self.assertEqual(reward[0], -20.)

    def test_both_partitions_block_real_agent_forces_and_report_contact(self):
        for index in range(2):
            with self.subTest(door=index):
                env = self.env(max_steps=20)
                door = env.oracle.doorways[index]
                q = env.physics.qpos.clone()
                q[:, env.task.agent_qpos[0]] = torch.tensor([door.x_min-.065, 1.])-env.task.agent_origin[0]
                env.physics.reset(torch.ones(3, dtype=torch.bool), q)
                actions = torch.zeros(3, 8, 2)
                actions[:, 0, 0] = 1.
                for _ in range(10):
                    _, _, _, term, trunc, info = env.step(actions)
                    self.assertTrue(info["stable"].all())
                    self.assertFalse((term | trunc).any())
                positions = env.task.geometry(env.physics.qpos, env.physics.qvel)[0]
                self.assertTrue((positions[:, 0, 0]+env.task.radii[0] <= door.x_min+.005).all())
                self.assertTrue((info["obstacle_collision_events"] > 0).all())

    def test_invalid_course_goal_and_initial_pose_rejected(self):
        for overrides in (dict(model_path=str(ROOT/"assets/arena.xml")),
                          dict(object_pose=(0., 0., 0.)), dict(goal_center=(0., 0.))):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.env(**overrides)
        root = ET.parse(self.cfg.resolved_model_path).getroot()
        for side in ("lower", "upper"):
            root.find(f".//geom[@name='obstacle_1_{side}']").set("pos", f"-.415 {'-1.675' if side == 'lower' else '1.675'} .25")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"overlap.xml"
            ET.ElementTree(root).write(path)
            with self.assertRaisesRegex(ValueError, "separated and ordered"):
                self.env(model_path=str(path))

    def test_train_snapshot_evaluate_resume_and_task_mismatch(self):
        sim = replace(self.sim, num_envs=2)
        cfg = MAPPOConfig(total_steps=8, rollout_steps=2, ppo_epochs=1, actor_hidden_size=8,
                          critic_hidden_size=8, video_interval_steps=0, tensorboard=False,
                          eval_interval_steps=4, eval_episodes=2)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            source = root/"source.xml"
            source.write_text(self.cfg.resolved_model_path.read_text())
            env_cfg = replace(self.cfg, model_path=str(source), max_steps=2)
            train(root/"run", env_cfg, sim, cfg)
            source.unlink()
            path = root/"run/checkpoints/latest.pt"
            with loaded(path, sim) as (agent, saved, _, payload):
                self.assertEqual(payload["task"], "hard_v1")
                self.assertEqual(saved.task, "hard")
                report = evaluate(agent, saved, sim, episodes=3, seed=123)
                self.assertEqual(report, evaluate(agent, saved, sim, episodes=3, seed=123))
                self.assertEqual(len(report["doorways"]), 2)
                self.assertEqual(len(report["reports"][0]["doorway_clearances_m"]), 2)
            from tshape_mjwarp.cli import main
            with patch("sys.argv", ["cli", "train", "--resume", str(path), "--total-steps", "12",
                                    "--run-dir", str(root/"resume")]):
                self.assertEqual(main(), 0)
            self.assertEqual(read(root/"resume/checkpoints/latest.pt")["steps"], 12)
            self.assertEqual(json.loads((root/"resume/manifest.json").read_text())["task"], "hard_v1")
            payload["task"] = "medium_v1"
            torch.save(payload, root/"bad.pt")
            with self.assertRaisesRegex(ValueError, "task does not match"):
                read(root/"bad.pt")
            payload["task"] = "hard_v1"
            payload["dimensions"]["observation_size"] = 55
            torch.save(payload, root/"bad.pt")
            with self.assertRaisesRegex(ValueError, "dimensions do not match"):
                read(root/"bad.pt")

    @unittest.skipUnless(shutil.which("ffmpeg"), "Hard video needs FFmpeg")
    def test_video_records_hard_geometry_and_progress(self):
        from tshape_mjwarp.mappo import MAPPO
        cfg = MAPPOConfig(actor_hidden_size=8, critic_hidden_size=8, video_width=64, video_height=64)
        agent = MAPPO(60, 59, num_agents=8, config=cfg)
        with tempfile.TemporaryDirectory() as directory:
            report = evaluate(agent, replace(self.cfg, max_steps=2), replace(self.sim, num_envs=1),
                              episodes=1, video_dir=directory)
            self.assertEqual(report["task"], "hard_v1")
            self.assertEqual(report["video"]["frames"], 3)
            self.assertTrue((Path(directory)/"policy.mp4").is_file())
            self.assertEqual(report["reports"][0]["doorways_crossed"], 0)

    def test_preview_cli_uses_hard_config_and_randomization(self):
        from tshape_mjwarp.cli import main
        with patch("sys.argv", ["cli", "preview", "--env-config", str(ROOT/"configs/hard.yaml"),
                                "--randomize-agents", "--seed", "123"]), \
             patch("tshape_mjwarp.evaluation.preview_arena", return_value={}) as preview, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(main(), 0)
        config, seed = preview.call_args.args
        self.assertEqual(config.task, "hard")
        self.assertTrue(config.randomize_agents)
        self.assertEqual(seed, 123)
