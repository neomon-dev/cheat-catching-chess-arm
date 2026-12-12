"""Cheat-catching robot chess arm.

The closed loop (overhead frame, board diff, analytic SO-101 IK, second
look) runs offline without a Cyberwave account. chess_arm.robot.CyberwaveRobotBackend
drives the live MuJoCo twin and is not constructed by the offline demo.
"""

__version__ = "0.1.0"
