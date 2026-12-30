"""Checks for the compact policy and its one-stroke adapter."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco

import aim
import five
import five_eval as rig
import policy
import robot


class FiveTests(unittest.TestCase):
    def test_size_and_dependencies(self):
        src = Path(five.__file__).read_bytes()
        self.assertLessEqual(len(src), 5000)
        self.assertEqual(len(src.splitlines()), 5)
        self.assertNotIn(b"\r", src)
        for node in ast.walk(ast.parse(src.decode("ascii"))):
            if isinstance(node, ast.Import):
                self.assertTrue(all(a.name in {"numpy", "cv2", "cmath"} for a in node.names))
            self.assertNotIsInstance(node, ast.ImportFrom)
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, {"open", "eval", "exec", "compile", "__import__"})

    def test_image_to_single_stroke(self):
        # This is a development case. A fresh benchmark never participates in this test.
        group, seed = "dense", 827340001
        m = robot.model(7)
        balls = rig.bench.layout(group, seed)
        with mujoco.Renderer(m, 500, 1000) as cam, \
                patch.object(aim, "plan", side_effect=AssertionError), \
                patch.object(policy, "detect", side_effect=AssertionError), \
                patch.object(robot, "execute", wraps=robot.execute) as execute:
            img = robot.draw(cam, robot.initialize(m, balls, robot.PARK), "top")
            img.flags.writeable = False
            with patch.object(mujoco, "mj_step", side_effect=AssertionError):
                centers, v = five.play(img)
                self.assertEqual((centers, v), five.play(img.copy()))
            self.assertEqual(len(centers), len(balls))
            for z, xy in zip(centers[:2], balls[:2]):
                self.assertLess(abs(z - complex(*xy)), .15)
            for xy in balls[2:]:
                self.assertLess(min(abs(z - complex(*xy)) for z in centers[2:]), .15)
            row, run = rig.trial(m, cam, group, seed)
            execute.assert_called_once()
            self.assertEqual(complex(row["vx"], row["vy"]), v)
            self.assertTrue(run["ok"], row)
            self.assertEqual(run["sunk"], [1])
            self.assertIn(("tip", "orb0"), run["contacts"])
            self.assertLess(run["prehit"], 1e-4)

    def test_no_shot_is_a_failure(self):
        m = robot.model(4)
        with mujoco.Renderer(m, 500, 1000) as cam, \
                patch.object(five, "play", return_value=([], 0j)), \
                patch.object(robot, "execute", side_effect=AssertionError):
            row, run = rig.trial(m, cam, "center", 15)
        self.assertIsNone(run)
        self.assertEqual(row["ok"], 0)


if __name__ == "__main__":
    unittest.main()
