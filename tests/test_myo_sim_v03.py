"""Regression tests for myo_sim v0.3 compatibility, edge cases, and hot paths."""

from __future__ import annotations

import copy
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from myosuite_soma import cli, soma
from myosuite_soma.compliant_muscle import (
    CompliantMuscle,
    CompliantMuscleSystem,
    CompliantParameters,
)
from myosuite_soma.physical_calibration import (
    fit_physical_model,
    validate_physical_model,
)
from myosuite_soma.physical_data import attachment_profile, dynamometer_observations
from myosuite_soma.physical_dynamics import validate_inverse_dynamics
from myosuite_soma.physical_model import (
    build_physical_model,
    physical_digest,
    save_physical_model,
)
from myosuite_soma.soma_geometry import (
    ContactMembership,
    FootContactConfig,
    GeometryConfig,
    JointTarget,
    deform_animation,
)
from myosuite_soma.soma_numeric import inspect_numeric_archive
from myosuite_soma.soma_retarget import (
    IKConfig,
    JointCouplings,
    SomaIKRetargeter,
    physical_parameter_digest,
)

from ._fixtures import create_synthetic_release

_DGF_XML = """<mujoco><compiler angle="radian"/>
<size nuser_actuator="11" nuserdata="3"/>
<option gravity="0 0 0" timestep="0.002"/>
<worldbody>
  <site name="orig_c" pos="0 0.35 0"/>
  <site name="orig_r" pos="0 -0.35 0"/>
  <body name="limb">
    <joint name="hinge" axis="0 0 1" limited="true" range="-0.8 0.8"/>
    <geom type="capsule" fromto="0 0 0 0.22 0 0" size="0.02" mass="1.2"/>
    <site name="ins_c" pos="0.2 0 0"/>
    <site name="ins_r" pos="0.2 0 0"/>
  </body>
</worldbody>
<tendon>
  <spatial name="ten_c"><site site="orig_c"/><site site="ins_c"/></spatial>
  <spatial name="ten_r"><site site="orig_r"/><site site="ins_r"/></spatial>
</tendon>
<actuator>
  <muscle name="mus_compliant" tendon="ten_c" force="200" lengthrange="0.28 0.52"
          range="0.5 1.5" user="1 200 0.22 0.16 0.15 10 0.04 1.55 1.0 0.6 0.0"/>
  <muscle name="mus_rigid" tendon="ten_r" force="150" lengthrange="0.28 0.52"
          range="0.5 1.5" user="2 150 0.24 0.16 0.0 10 0.04 1.55 1.2 0.6 0.0"/>
</actuator>
</mujoco>"""


def _syn_profile(**edits):
    return {
        "version": 1,
        "provenance": {"status": "synthetic", "source": "v0.3 unit regression"},
        **edits,
    }


def test_dgf_actuator_user_stays_synchronized_across_build_fit_and_portable_export(
    tmp_path,
):
    spec = mujoco.MjSpec.from_string(_DGF_XML)
    built = build_physical_model(
        spec,
        _syn_profile(
            muscles={
                "mus_compliant": {
                    "force_N": 340.0,
                    "optimal_fibre_length_m": 0.18,
                    "tendon_slack_length_m": 0.19,
                    "passive_force_max": 1.3,
                },
                "mus_rigid": {
                    "force_N": 260.0,
                    "range": [0.6, 1.4],
                },
            }
        ),
        allow_synthetic=True,
    )
    user_c = built.model.actuator_user[0]
    user_r = built.model.actuator_user[1]
    assert user_c[1] == pytest.approx(340.0)
    assert user_c[2] == pytest.approx(0.18)
    assert user_c[3] == pytest.approx(0.19)
    old_fpmax = spec.compile().actuator_biasprm[0, 7]
    assert user_c[8] == pytest.approx(1.0 * 1.3 / old_fpmax)
    assert user_r[1] == pytest.approx(260.0)
    assert user_r[2] == pytest.approx(0.24 * (1.0 / 0.8))

    out_dir = save_physical_model(built, tmp_path / "exported_dgf")
    mjb_loaded = mujoco.MjModel.from_binary_path(str(out_dir / "model.mjb"))
    np.testing.assert_allclose(mjb_loaded.actuator_user, built.model.actuator_user)
    if (out_dir / "model.zip").is_file():
        with (out_dir / "model.zip").open("rb") as stream:
            zip_loaded = mujoco.MjSpec.from_zip(stream).compile()
        np.testing.assert_allclose(
            zip_loaded.actuator_user, built.model.actuator_user, rtol=6e-6, atol=1e-9
        )

    # Zero slack is rejected on compliant DGF (kind=1) and allowed on rigid DGF (kind=2).
    with pytest.raises(ValueError, match="Compliant DGF actuator"):
        build_physical_model(
            spec,
            _syn_profile(
                muscles={
                    "mus_compliant": {
                        "optimal_fibre_length_m": 0.30,
                        "tendon_slack_length_m": 0.0,
                    }
                }
            ),
            allow_synthetic=True,
        )


def test_installed_compliant_plant_state_is_rejected_with_actionable_guidance():
    installed = mujoco.MjModel.from_xml_string(_DGF_XML)
    installed.actuator_gaintype[0] = int(mujoco.mjtGain.mjGAIN_FIXED)
    installed.actuator_biastype[0] = int(mujoco.mjtBias.mjBIAS_AFFINE)
    with pytest.raises(ValueError, match="CompliantTendons"):
        build_physical_model(installed, _syn_profile(), allow_synthetic=True)
    with pytest.raises(ValueError, match="CompliantTendons"):
        CompliantMuscleSystem(
            installed,
            {
                "version": 1,
                "provenance": {"status": "synthetic", "source": "test"},
                "muscles": {
                    "mus_compliant": {
                        "force_N": 200.0,
                        "optimal_fibre_length_m": 0.22,
                        "tendon_slack_length_m": 0.16,
                    }
                },
            },
            allow_synthetic=True,
        )


def test_isometric_muscle_and_scoped_site_recompute_preserve_valid_ranges():
    xml = """<mujoco><compiler angle="radian"/>
    <worldbody>
      <body name="torso" pos="0 0 1">
        <geom size="0.05" mass="1"/>
        <site name="iso_a" pos="0 0 0"/>
        <site name="iso_b" pos="0 0 0.25"/>
        <site name="mov_orig" pos="0 0.1 0"/>
        <body name="arm" pos="0 0 -0.2">
          <joint name="elv" axis="1 0 0" limited="true" range="-0.6 0.6"/>
          <geom size="0.03" mass="0.5"/>
          <site name="mov_ins" pos="0 0.08 -0.18"/>
        </body>
      </body>
    </worldbody>
    <tendon>
      <spatial name="ten_iso"><site site="iso_a"/><site site="iso_b"/></spatial>
      <spatial name="ten_mov"><site site="mov_orig"/><site site="mov_ins"/></spatial>
    </tendon>
    <actuator>
      <muscle name="iso_mus" tendon="ten_iso" force="120" lengthrange="0.24 0.26"/>
      <muscle name="mov_mus" tendon="ten_mov" force="180" lengthrange="0.18 0.30"/>
    </actuator></mujoco>"""
    source = mujoco.MjModel.from_xml_string(xml)
    # Editing only mov_ins recomputes only mov_mus, leaving iso_mus untouched.
    scoped = build_physical_model(
        source,
        _syn_profile(sites={"mov_ins": {"pos_m": [0.0, 0.09, -0.20]}}),
        allow_synthetic=True,
    )
    assert scoped.report["lengthrange_recomputed"] == ["mov_mus"]
    np.testing.assert_array_equal(
        scoped.model.actuator_lengthrange[0], source.actuator_lengthrange[0]
    )
    # Editing iso_b shifts iso_mus via kinematic fallback instead of failing on zero acc0.
    iso_shifted = build_physical_model(
        source,
        _syn_profile(sites={"iso_b": {"pos_m": [0.0, 0.0, 0.27]}}),
        allow_synthetic=True,
    )
    assert iso_shifted.report["lengthrange_recomputed"] == ["iso_mus"]
    np.testing.assert_allclose(
        iso_shifted.model.actuator_lengthrange[0], [0.26, 0.28], atol=1e-9
    )


def test_fixed_joint_tendon_unloader_and_mixed_actuator_rom_checks():
    xml = """<mujoco><compiler angle="radian"/>
    <option gravity="0 0 0" timestep="0.002"/>
    <worldbody>
      <site name="s_orig" pos="0 0.25 0"/>
      <body name="spine">
        <joint name="lumbar" axis="0 0 1" limited="true" range="-0.5 0.5"/>
        <geom type="sphere" size="0.05" mass="2"/>
        <site name="s_ins" pos="0.18 0 0"/>
      </body>
    </worldbody>
    <tendon>
      <spatial name="erector_path"><site site="s_orig"/><site site="s_ins"/></spatial>
      <fixed name="iap_tendon"><joint joint="lumbar" coef="-0.04"/></fixed>
    </tendon>
    <actuator>
      <muscle name="erector" tendon="erector_path" force="300" lengthrange="0.22 0.38"/>
      <muscle name="iap_lumbar" tendon="iap_tendon" force="80" lengthrange="-0.02 0.02"/>
    </actuator></mujoco>"""
    source = mujoco.MjModel.from_xml_string(xml)
    truth = copy.copy(source)
    truth.actuator_gainprm[0, 2] = truth.actuator_biasprm[0, 2] = 420.0
    n = 24
    qpos = np.linspace(-0.4, 0.4, n)[:, None]
    qvel = np.zeros_like(qpos)
    act = np.column_stack([np.linspace(0.2, 0.8, n), np.full(n, 0.15)])
    torques = np.zeros((n, 1))
    d = mujoco.MjData(truth)
    for idx in range(n):
        d.qpos[:] = qpos[idx]
        d.act[:] = act[idx]
        mujoco.mj_forward(truth, d)
        torques[idx] = d.qfrc_actuator
    obs = {
        "version": 1,
        "time": np.tile(np.arange(n // 2) * 0.01, 2),
        "qpos": qpos,
        "qvel": qvel,
        "activation": act,
        "joint_torque_Nm": torques,
        "actuator_names": ["erector", "iap_lumbar"],
        "dof_names": ["lumbar"],
        "recording_ids": np.array(["train"] * (n // 2) + ["val"] * (n // 2)),
        "provenance": {"status": "synthetic", "source": "iap fixture"},
        "activation_source": "synthetic",
    }
    cfg = {
        "version": 1,
        "holdout_recordings": ["val"],
        "muscles": {"erector": {"force_N": [100.0, 800.0]}},
        "rollout_steps": 10,
    }
    res = fit_physical_model(source, obs, cfg, allow_synthetic=True)
    assert res.model.actuator_gainprm[0, 2] == pytest.approx(420.0, abs=1e-4)
    assert (
        res.report["checks"]["native_muscle_lengths"]["iap_lumbar"]["units"]
        == "native_transmission_units"
    )
    # Full recompute_lengthrange=True also handles signed fixed-joint tendon ranges.
    rebuilt_iap = build_physical_model(
        source, _syn_profile(recompute_lengthrange=True), allow_synthetic=True
    )
    assert "iap_lumbar" in rebuilt_iap.report["lengthrange_recomputed"]
    assert rebuilt_iap.model.actuator_lengthrange[1, 0] < 0

    # Non-muscle actuators are explicitly rejected rather than misinterpreting qfrc_actuator.
    mixed_xml = xml.replace(
        "</actuator>",
        '<motor name="assist_motor" joint="lumbar" gear="1"/></actuator>',
    )
    mixed_model = mujoco.MjModel.from_xml_string(mixed_xml)
    with pytest.raises(ValueError, match="spatial tendon transmissions"):
        validate_physical_model(mixed_model, obs, cfg, allow_synthetic=True)
    # Fitting force_N directly on the fixed-joint tendon unloader is still rejected.
    cfg_bad = {**cfg, "muscles": {"iap_lumbar": {"force_N": [10.0, 200.0]}}}
    with pytest.raises(ValueError, match="fixed-joint tendon"):
        fit_physical_model(source, obs, cfg_bad, allow_synthetic=True)


def test_tendon_equality_couplings_and_welded_root_ik_and_inverse_dynamics(tmp_path):
    xml = """<mujoco><compiler angle="radian"/>
    <option gravity="0 0 0"/>
    <worldbody>
      <body name="Full Body" pos="0 0 0.8">
        <freejoint name="root"/>
        <inertial pos="0 0 0" mass="4" diaginertia="0.1 0.1 0.1"/>
        <body name="pelvis" euler="0 0 0.2">
          <inertial pos="0 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
          <site name="fdp_orig" pos="0 0 0.1"/>
          <body name="finger" pos="0.2 0 0">
            <joint name="mcp" axis="0 1 0" limited="true" range="-0.7 0.7"/>
            <inertial pos="0.1 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
            <site name="fdp_ins" pos="0.15 0 0"/>
          </body>
          <body name="node_lum" pos="0.05 0 0">
            <joint name="node_slide" type="slide" axis="1 0 0"/>
            <inertial pos="0 0 0" mass="0.05" diaginertia="0.001 0.001 0.001"/>
          </body>
        </body>
      </body>
    </worldbody>
    <tendon>
      <spatial name="fdp_ten"><site site="fdp_orig"/><site site="fdp_ins"/></spatial>
      <fixed name="node_ten"><joint joint="node_slide" coef="1.0"/></fixed>
    </tendon>
    <equality>
      <tendon tendon1="node_ten" tendon2="fdp_ten" polycoef="0 1 0 0 0"/>
    </equality>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    domain = JointCouplings(model)
    assert domain.joints == [model.joint("mcp").id]
    pose = model.qpos0.copy()
    pose[model.jnt_qposadr[model.joint("mcp").id]] = 0.35
    resolved = domain.apply(pose)
    data = mujoco.MjData(model)
    data.qpos[:] = resolved
    mujoco.mj_forward(model, data)
    eq_mask = np.asarray(data.efc_type, dtype=int) == int(
        mujoco.mjtConstraint.mjCNSTR_EQUALITY
    )
    assert eq_mask.any()
    np.testing.assert_allclose(data.efc_pos[eq_mask], 0.0, atol=1e-14)

    # Inverse dynamics projects virtual work across the tendon-coupled helper joint.
    inv_obs = {
        "version": 1,
        "time": np.array([0.0, 0.02]),
        "qpos": np.stack([model.qpos0, resolved]),
        "qvel": np.zeros((2, model.nv)),
        "qacc": np.zeros((2, model.nv)),
        "external_forces": [],
        "provenance": {"status": "synthetic", "source": "tendon eq test"},
    }
    inv_report = validate_inverse_dynamics(model, inv_obs, allow_synthetic=True)
    np.testing.assert_allclose(
        inv_report["projected_required_generalized_force"], 0.0, atol=1e-12
    )

    # IK retargeter handles pelvis welded to Full Body freejoint.
    ref_d = mujoco.MjData(model)
    ref_d.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, ref_d)
    pelvis_mat = ref_d.xmat[model.body("pelvis").id].reshape(3, 3)
    profile = soma.SomaConfig(
        data_root=tmp_path,
        subject="S1",
        checkpoint=tmp_path / "dummy.pth",
        body_map={
            "Hips": soma.BodyMapping("pelvis", "world"),
            "Finger": soma.BodyMapping("finger", "pelvis", basis=pelvis_mat),
        },
        rest_qpos=model.qpos0.copy(),
        anchor_body="pelvis",
        root_body="pelvis",
        anchor_joint="Hips",
    )
    predictor = SimpleNamespace(
        joint_names=("Hips", "Finger"),
        parents=np.array([-1, 0]),
        rest_joints=np.array(
            [ref_d.xpos[model.body("pelvis").id], ref_d.xpos[model.body("finger").id]]
        ),
    )
    ik_cfg = IKConfig(
        landmarks={"Finger": JointTarget(body="finger")},
        orientation_weights={"Finger": 1.0},
        temporal_weight=0.0,
        neutral_weight=0.0,
    )
    solver = SomaIKRetargeter(model, profile, predictor, ik_cfg)
    rotations = np.array([np.eye(3), Rotation.from_euler("y", 0.25).as_matrix()])
    positions = predictor.rest_joints.copy()
    positions += np.array([0.1, -0.05, 0.02])
    solved, metrics = solver.solve(rotations, positions)
    assert metrics["success"]
    assert max(metrics["source_anchor_errors_mm"].values()) < 1e-4
    check_d = mujoco.MjData(model)
    check_d.qpos[:] = solved
    mujoco.mj_kinematics(model, check_d)
    np.testing.assert_allclose(
        check_d.xpos[model.body("pelvis").id], positions[0], atol=1e-7
    )

    # IK retargeter also solves mjJNT_BALL shoulder joints (gh_joint_r/l in v0.3) within cone limits.
    ball_model = mujoco.MjModel.from_xml_string(
        '<mujoco><compiler angle="radian"/><worldbody>'
        '<body name="torso" pos="0 0 1"><freejoint name="root"/><geom size="0.05"/>'
        '<body name="humerus" pos="0 -0.2 0">'
        '<joint name="gh_joint_r" type="ball" limited="true" range="0 1.2"/>'
        '<geom size="0.03"/><body name="hand" pos="0 0 -0.3"><geom size="0.02"/></body>'
        "</body></body></worldbody></mujoco>"
    )
    ball_ref = mujoco.MjData(ball_model)
    ball_ref.qpos[:] = ball_model.qpos0
    mujoco.mj_kinematics(ball_model, ball_ref)
    ball_profile = soma.SomaConfig(
        data_root=tmp_path,
        subject="S1",
        checkpoint=tmp_path / "dummy.pth",
        body_map={
            "Hips": soma.BodyMapping("torso", "world"),
            "Arm": soma.BodyMapping("humerus", "torso"),
        },
        rest_qpos=ball_model.qpos0.copy(),
        anchor_body="torso",
        root_body="torso",
        anchor_joint="Hips",
    )
    ball_pred = SimpleNamespace(
        joint_names=("Hips", "Arm"),
        parents=np.array([-1, 0]),
        rest_joints=np.array(
            [
                ball_ref.xpos[ball_model.body("torso").id],
                ball_ref.xpos[ball_model.body("hand").id],
            ]
        ),
    )
    ball_ik = IKConfig(
        landmarks={"Arm": JointTarget(body="hand")},
        orientation_weights={"Arm": 1.0},
        initial_guesses=({"gh_joint_r": [0.1, -0.2, 0.0]},),
        temporal_weight=0.001,
        neutral_weight=0.0,
    )
    ball_solver = SomaIKRetargeter(ball_model, ball_profile, ball_pred, ball_ik)
    target_rot = Rotation.from_rotvec([0.35, -0.45, 0.25]).as_matrix()
    target_d = mujoco.MjData(ball_model)
    target_d.qpos[:] = ball_model.qpos0
    mujoco.mju_mat2Quat(target_d.qpos[7:11], target_rot.reshape(-1))
    mujoco.mj_kinematics(ball_model, target_d)
    target_pos = np.array(
        [
            target_d.xpos[ball_model.body("torso").id],
            target_d.xpos[ball_model.body("hand").id],
        ]
    )
    solved_ball, ball_metrics = ball_solver.solve(
        np.array([np.eye(3), target_rot]), target_pos
    )
    assert ball_metrics["success"]
    assert max(ball_metrics["source_anchor_errors_mm"].values()) < 1e-3
    # Warm-start with negated quaternion (-q == q) preserves continuity.
    solved_neg = solved_ball.copy()
    solved_neg[7:11] *= -1.0
    _, warm_metrics = ball_solver.solve(
        np.array([np.eye(3), target_rot]), target_pos, previous=solved_neg
    )
    assert max(warm_metrics["source_anchor_errors_mm"].values()) < 1e-3


def test_windows_safe_zip_fallback_and_edge_case_validations(tmp_path, monkeypatch):
    # Simulate duplicate default class XML failure inside MjSpec.from_zip while file is open.
    built = build_physical_model(
        mujoco.MjSpec.from_string(_DGF_XML), _syn_profile(), allow_synthetic=True
    )
    real_from_zip = mujoco.MjSpec.from_zip

    def failing_from_zip(stream):
        # Touch the stream then fail, matching MuJoCo's repeated default class error.
        if hasattr(stream, "read"):
            stream.read(16)
        raise ValueError("XML Error: repeated default class name")

    monkeypatch.setattr(mujoco.MjSpec, "from_zip", failing_from_zip)
    out = save_physical_model(built, tmp_path / "fallback_win")
    monkeypatch.setattr(mujoco.MjSpec, "from_zip", real_from_zip)
    assert (out / "model.mjb").is_file()
    assert not (out / "model.zip").exists()
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["editable_spec_available"] is False
    assert "repeated default class" in report["editable_export_note"]

    # Geometry min_jacobian close to 1.0 produces finite non-NaN output.
    anim = soma.SomaAnimation(
        np.array([0.0, 0.04]),
        (
            soma.AnimatedMesh(
                "Skin",
                np.array([[0, 1, 2]]),
                np.zeros((2, 3, 3), dtype=np.float32),
                kind="skin",
            ),
        ),
    )
    gmodel = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom name="floor" type="plane" size="1 1 0.01" contype="0" conaffinity="0"/>'
        '<body name="pelvis"><joint name="j" limited="true" range="-1 1"/>'
        '<geom name="foot_col" type="sphere" size="0.04" contype="0" conaffinity="0"/>'
        '<body name="foot" pos="0 0 -0.4"><geom size="0.02"/>'
        '<body name="toe" pos="0.1 0 0"><geom size="0.02"/></body></body></body></worldbody>'
        '<contact><pair geom1="floor" geom2="foot_col"/></contact></mujoco>'
    )
    gcfg = GeometryConfig(
        landmarks={
            "Hips": JointTarget(body="pelvis"),
            "Foot": JointTarget(body="foot"),
            "Toe": JointTarget(body="toe"),
        },
        min_jacobian=0.999999,
        contacts=(
            FootContactConfig(
                ankle="Foot",
                toe="Toe",
                collision_geoms=("foot_col",),
                floor_geom="floor",
            ),
        ),
    )
    src_j = np.broadcast_to(
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.4], [0.1, 0.0, -0.4]]), (2, 3, 3)
    ).copy()
    membership = ContactMembership({"Foot": {"Skin": np.ones(3, dtype=float)}})
    deformed = deform_animation(
        anim,
        source_joints=src_j,
        joint_names=("Hips", "Foot", "Toe"),
        parents=np.array([-1, 0, 1]),
        model=gmodel,
        qpos=np.zeros((2, 1)),
        config=gcfg,
        contact_membership=membership,
    )
    assert np.isfinite(deformed.animation.meshes[0].points).all()

    # NPY v3.0 header support in inspect_numeric_archive.
    import struct

    npy_v3_zip = tmp_path / "v3_archive.npz"
    arr = np.zeros((2, 3), dtype=np.float32)
    header_body = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }"
    pad = (-((10 + len(header_body) + 1) % 64)) % 64
    header_bytes = header_body + (b" " * pad) + b"\n"
    with zipfile.ZipFile(npy_v3_zip, "w") as zf, zf.open("arr.npy", "w") as entry:
        entry.write(b"\x93NUMPY\x03\x00" + struct.pack("<I", len(header_bytes)))
        entry.write(header_bytes)
        entry.write(arr.tobytes())
    inspect_numeric_archive(npy_v3_zip, max_bytes=1024 * 1024)

    # Exact boundary root when CompliantMuscle upper equals lower at slack MTU.
    params = CompliantParameters(
        force_N=100.0,
        optimal_fibre_length_m=0.1,
        tendon_slack_length_m=0.1,
        min_fibre_ratio=0.5,
        max_fibre_ratio=1.6,
    )
    cm = CompliantMuscle(params)
    eq_state = cm.initialize(0.05, activation=0.0)
    assert eq_state["fibre_length_m"] == pytest.approx(0.05)

    # Boolean-as-number guards across data, IK, and conditioning configs.
    with pytest.raises(ValueError, match="scale"):
        attachment_profile(
            {
                "units": "m",
                "coordinate_frame": "published_specimen_rest_frame",
                "points": [],
            },
            gmodel,
            {},
            rotation=np.eye(3),
            translation_m=np.zeros(3),
            scale=True,
        )
    with pytest.raises(ValueError):
        dynamometer_observations(
            {"time": np.array([0.0, 0.1]), "channels": {"c": np.array([0.0, 0.1])}},
            {
                "provenance": {"status": "synthetic", "source": "test"},
                "target_type": "actuator",
                "torque_convention": "flexion+",
                "qpos_reference": [0.0],
                "qvel_reference": [0.0],
                "qpos_index": True,
                "dof_index": 0,
                "angle": {"channel": "c", "gain": 1.0, "offset": 0.0},
                "torque": {"channel": "c", "gain": 1.0, "offset": 0.0},
                "activations": {"m": {"constant": 0.1}},
            },
        )
    bad_ik_path = tmp_path / "bad_ik.json"
    bad_ik_path.write_text(
        json.dumps(
            {
                "landmarks": {"Hips": {"body": "pelvis"}},
                "orientation_weights": {"Hips": True},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        IKConfig.from_json(bad_ik_path)


# Needs myo_sim-v0.3 at 81a3a08b, because later commits lack myofullbody_simple.
# See examples/README.md for the removal condition.
def test_myo_sim_v03_live_models_end_to_end(tmp_path):
    myo_sim = pytest.importorskip("myo_sim")

    # 1. Doctor reports myo-sim version.
    # 2. Build and save myofullbody on Windows (verifies DGF sync + MJB export fallback).
    fullbody_spec = myo_sim.load_spec("myofullbody", build_kwargs={"postures": True})
    fb_base = fullbody_spec.compile()
    gid0 = fb_base.actuator("glmed1_r").id
    tid0 = int(fb_base.actuator_trnid[gid0, 0])
    sid0 = int(fb_base.wrap_objid[fb_base.tendon_adr[tid0]])
    sname = mujoco.mj_id2name(fb_base, mujoco.mjtObj.mjOBJ_SITE, sid0)
    shifted_pos = (fb_base.site_pos[sid0] + np.array([0.002, 0.0, 0.0])).tolist()
    fullbody_profile = _syn_profile(
        muscles={"glmed1_r": {"force_N": 650.0}},
        sites={sname: {"pos_m": shifted_pos}},
    )
    built_fb = build_physical_model(
        fullbody_spec, fullbody_profile, allow_synthetic=True
    )
    gid = built_fb.model.actuator("glmed1_r").id
    assert built_fb.model.actuator_gainprm[gid, 2] == pytest.approx(650.0)
    assert built_fb.model.actuator_user[gid, 1] == pytest.approx(650.0)
    assert "glmed1_r" in built_fb.report["lengthrange_recomputed"]
    saved_fb = save_physical_model(built_fb, tmp_path / "myofullbody_built")
    reloaded_fb = mujoco.MjModel.from_binary_path(str(saved_fb / "model.mjb"))
    assert physical_digest(reloaded_fb) == physical_digest(built_fb.model)
    fb_report = json.loads((saved_fb / "report.json").read_text(encoding="utf-8"))
    source_xml_portable = True
    try:
        mujoco.MjModel.from_xml_string(fullbody_spec.to_xml())
    except ValueError:
        source_xml_portable = False
    if source_xml_portable:
        assert fb_report["editable_spec_available"] is True
        assert (saved_fb / "model.zip").is_file()
        assert (saved_fb / "model.xml").is_file()
        with (saved_fb / "model.zip").open("rb") as stream:
            zip_fb = mujoco.MjSpec.from_zip(stream).compile()
        np.testing.assert_allclose(
            zip_fb.actuator_user[gid, 1], 650.0, rtol=6e-6, atol=1e-9
        )

    # Also verify standalone myohead and mirrored myohand_l copy/save cleanly without def_map crash.
    head_spec = myo_sim.load_spec("myohead")
    built_head = build_physical_model(head_spec, _syn_profile(), allow_synthetic=True)
    saved_head = save_physical_model(built_head, tmp_path / "myohead_built")
    assert (saved_head / "model.mjb").is_file()
    if "myohand_l" in getattr(myo_sim, "FRAGMENT_SPEC_BUILDERS", {}):
        hand_l_spec = myo_sim.FRAGMENT_SPEC_BUILDERS["myohand_l"]()
        built_hl = build_physical_model(
            hand_l_spec, _syn_profile(), allow_synthetic=True
        )
        saved_hl = save_physical_model(built_hl, tmp_path / "myohand_l_built")
        assert (saved_hl / "model.mjb").is_file()

    # Verify myo_sim v0.3 CompliantTendons runtime picks up personalized force_N!
    from myo_sim.compliant import CompliantTendons

    plant = CompliantTendons(reloaded_fb)
    if gid in plant.rec.actuator:
        idx_in_rec = int(np.flatnonzero(plant.rec.actuator == gid)[0])
        assert plant.rec.f0[idx_in_rec] == pytest.approx(650.0)
    else:
        idx_in_rig = int(np.flatnonzero(plant.rigid.actuator == gid)[0])
        assert plant.rigid.f0[idx_in_rig] == pytest.approx(650.0)
    plant.install(reloaded_fb)
    try:
        d = mujoco.MjData(reloaded_fb)
        mujoco.mj_fwdPosition(reloaded_fb, d)
        plant.equilibrate(reloaded_fb, d)
        d.ctrl[gid] = 0.5
        plant.update(reloaded_fb, d)
        mujoco.mj_step(reloaded_fb, d)
        assert np.isfinite(d.qacc).all()
        with pytest.raises(ValueError, match="CompliantTendons"):
            build_physical_model(reloaded_fb, _syn_profile(), allow_synthetic=True)
    finally:
        plant.restore(reloaded_fb)

    # 3. Full recompute_lengthrange=True succeeds on myoarm_r (slides, ball, pulleys, tendon eqs).
    arm_m = myo_sim.load_model("myoarm_r")
    recomputed = build_physical_model(
        arm_m, _syn_profile(recompute_lengthrange=True), allow_synthetic=True
    )
    assert len(recomputed.report["lengthrange_recomputed"]) == arm_m.nu

    # 4. Validate physical model on myotorso (includes iap_lumbar_r/l fixed-joint tendons).
    from myosuite_soma.physical_calibration import _coordinates

    torso = myo_sim.load_model("myotorso_rigid")
    act_names = [
        mujoco.mj_id2name(torso, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        for i in range(torso.nu)
    ]
    td = mujoco.MjData(torso)
    qpos_t = np.tile(torso.qpos0, (6, 1))
    qvel_t = np.zeros((6, torso.nv))
    act_t = np.full((6, torso.nu), 0.1)
    fe_jnt = np.array([torso.joint("flex_extension").id], dtype=int)
    torq_t = np.zeros((6, 1))
    for i in range(6):
        qpos_t[i], mapping = _coordinates(torso, qpos_t[i], fe_jnt, project=True)
        td.qpos[:] = qpos_t[i]
        td.act[:] = act_t[i]
        mujoco.mj_forward(torso, td)
        torq_t[i] = td.qfrc_actuator @ mapping
    val_rep = validate_physical_model(
        torso,
        {
            "version": 1,
            "time": np.arange(6) * 0.02,
            "qpos": qpos_t,
            "qvel": qvel_t,
            "activation": act_t,
            "joint_torque_Nm": torq_t,
            "actuator_names": act_names,
            "dof_names": ["flex_extension"],
            "recording_ids": np.array(["r1"] * 6),
            "provenance": {"status": "synthetic", "source": "v0.3 torso check"},
            "activation_source": "synthetic",
        },
        {"version": 1, "rom_samples": 3, "rollout_steps": 5},
        allow_synthetic=True,
    )
    assert val_rep["metrics"]["all"]["max_abs_error_Nm"] < 1e-10

    # 5. JointCouplings and validate_inverse_dynamics work on myohand_r and myofullbody.
    hand = myo_sim.load_model("myohand_r")
    hand_couplings = JointCouplings(hand)
    hand_pose = hand_couplings.apply(hand.qpos0)
    hd = mujoco.MjData(hand)
    hd.qpos[:] = hand_pose
    mujoco.mj_forward(hand, hd)
    eq_mask = np.asarray(hd.efc_type, dtype=int) == int(
        mujoco.mjtConstraint.mjCNSTR_EQUALITY
    )
    np.testing.assert_allclose(hd.efc_pos[eq_mask], 0.0, atol=1e-13)
    inv_hand = validate_inverse_dynamics(
        hand,
        {
            "version": 1,
            "time": np.array([0.0, 0.01]),
            "qpos": np.stack([hand_pose, hand_pose]),
            "qvel": np.zeros((2, hand.nv)),
            "qacc": np.zeros((2, hand.nv)),
            "external_forces": [],
            "provenance": {"status": "synthetic", "source": "v0.3 hand invdyn"},
        },
        allow_synthetic=True,
    )
    assert inv_hand["joint_equality_kinematics"]["within_declared_tolerance"]

    # Verify examples/soma_v03_fullbody_ik.json parses and binds cleanly to myofullbody.
    repo_root = Path(__file__).resolve().parents[1]
    v03_ik = IKConfig.from_json(repo_root / "examples" / "soma_v03_fullbody_ik.json")
    fb = built_fb.model
    fb_couplings = JointCouplings(fb)
    supported_ik_joints = set(fb_couplings.joints) | set(fb_couplings.ball_joints)
    assert fb.joint("gh_joint_r").id in fb_couplings.ball_joints
    assert fb.joint("gh_joint_l").id in fb_couplings.ball_joints
    for guess in v03_ik.initial_guesses:
        for jname in guess:
            assert fb.joint(jname).id in supported_ik_joints
    assert physical_parameter_digest(fb) != physical_parameter_digest(
        myo_sim.load_model("myofullbody")
    )

    # 6. CLI --myo-sim integration for physical build and export-glb rigged.
    prof_path = tmp_path / "legs_prof.json"
    prof_path.write_text(
        json.dumps(_syn_profile(muscles={"soleus_r": {"force_N": 4100.0}})),
        encoding="utf-8",
    )
    cli_out = tmp_path / "cli_legs_out"
    cli.main(
        [
            "physical",
            "build",
            "--myo-sim",
            "myolegs",
            "--profile",
            str(prof_path),
            "--output",
            str(cli_out),
            "--allow-synthetic",
        ]
    )
    cli_m = mujoco.MjModel.from_binary_path(str(cli_out / "model.mjb"))
    sid = cli_m.actuator("soleus_r").id
    assert cli_m.actuator_gainprm[sid, 2] == pytest.approx(4100.0)
    assert cli_m.actuator_user[sid, 1] == pytest.approx(4100.0)

    root, ckpt = create_synthetic_release(tmp_path)
    soma_cfg_path = tmp_path / "soma_legs.json"
    soma_cfg_path.write_text(
        json.dumps(
            {
                "data_root": str(root),
                "subject": "S1",
                "checkpoint": str(ckpt),
                "device": "cpu",
                "body_map": {
                    "Hips": {"body": "pelvis", "parent_body": "world"},
                    "RightArm": {"body": "femur_r", "parent_body": "pelvis"},
                    "RightForeArm": {"body": "tibia_r", "parent_body": "femur_r"},
                },
                "root_body": "pelvis",
                "anchor_body": "pelvis",
                "anchor_joint": "Hips",
            }
        ),
        encoding="utf-8",
    )
    glb_out = tmp_path / "legs_rigged.glb"
    cli.main(
        [
            "export-glb",
            "rigged",
            "--config",
            str(soma_cfg_path),
            "--myo-sim",
            "myolegs_rigid",
            str(glb_out),
        ]
    )
    assert glb_out.is_file()

    # 7. Verify v0.3 SOMA fullbody JSON configs and skin adaptation on live models.
    from myosuite_soma.skin_adapt import (
        Skin,
        adapt_skin_to_model,
        attach_skin_to_spec,
        save_skn,
        verify_mujoco_skin,
    )

    sm = myo_sim.load_model("myofullbody_simple")
    soma_joints = (
        "Hips",
        "Spine",
        "Spine1",
        "Spine2",
        "Spine3",
        "Spine4",
        "Neck",
        "Head",
        "RightShoulder",
        "RightArm",
        "RightForeArm",
        "RightHand",
        "LeftShoulder",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
        "RightToeBase",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftToeBase",
    )
    soma_parents = np.array(
        [
            -1,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            3,
            8,
            9,
            10,
            3,
            12,
            13,
            14,
            0,
            16,
            17,
            18,
            0,
            20,
            21,
            22,
        ]
    )
    for cfg_name, mdl in (
        ("soma_s1_v03_fullbody.json", fb),
        ("soma_s1_v03_fullbody_simple.json", sm),
    ):
        s_cfg = soma.SomaConfig.from_json(repo_root / "examples" / cfg_name)
        assert s_cfg.rest_qpos.shape == (mdl.nq,)
        rots = soma.retarget_rotations(
            s_cfg, mdl, mdl.qpos0[None], soma_joints, soma_parents
        )
        assert rots.shape == (1, len(soma_joints), 3, 3)

    fb_rest = mujoco.MjData(fb)
    fb_rest.qpos[:] = fb.qpos0
    mujoco.mj_forward(fb, fb_rest)
    live_bones = [
        "torso",
        "head",
        "lunate_r",
        "lunate_l",
        "2proxph_r",
        "distal_thumb_l",
    ]
    live_bids = [fb.body(n).id for n in live_bones]
    pts = np.array(
        [
            [-0.025, 0.20, 1.48],
            [-0.025, 0.20, 1.58],
            [-0.025, 0.20, 1.66],
            [-0.21, 0.19, 0.91],
            [-0.22, 0.19, 0.80],
            [0.16, 0.19, 0.78],
        ],
        dtype=np.float32,
    )
    live_skin = Skin(
        vert=pts,
        texcoord=np.zeros((0, 2), dtype=np.float32),
        face=np.array([[0, 1, 2], [1, 3, 4], [2, 3, 5]], dtype=np.int32),
        bone_names=live_bones,
        bindpos=fb_rest.xpos[live_bids].astype(np.float32),
        bindquat=fb_rest.xquat[live_bids].astype(np.float32),
        vertid=[
            np.array([0, 1], dtype=np.int32),
            np.array([1, 2], dtype=np.int32),
            np.array([3], dtype=np.int32),
            np.array([5], dtype=np.int32),
            np.array([4], dtype=np.int32),
            np.array([5], dtype=np.int32),
        ],
        vertweight=[
            np.array([1.0, 0.6], dtype=np.float32),
            np.array([0.4, 1.0], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            np.array([0.3], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            np.array([0.7], dtype=np.float32),
        ],
    )
    _adapted_fb, rep_fb = adapt_skin_to_model(live_skin, fb)
    assert len(rep_fb["cervical_bones_added"]) == 7
    adapted_sm, rep_sm = adapt_skin_to_model(live_skin, sm, hierarchy_model=fb)
    assert rep_sm["folded_bones"] == {
        "2proxph_r": "lunate_r",
        "distal_thumb_l": "lunate_l",
    }
    sm_skn_path = save_skn(adapted_sm, tmp_path / "live_sm.skn")
    mjv_check = verify_mujoco_skin(sm_skn_path, sm)
    assert mjv_check["mjv_parity_error_m"] < 1e-6
    sm_spec = myo_sim.load_spec("myofullbody_simple")
    attach_skin_to_spec(sm_spec, sm_skn_path)
    assert sm_spec.compile().nskin == 1


def test_skin_adapt_and_soma_config_adaptation_synthetic(tmp_path):
    from myosuite_soma.skin_adapt import (
        Skin,
        SkinPose,
        adapt_soma_config_dict,
        export_skin_glb,
        fold_skin_bones,
        load_skn,
        read_skin_glb,
        save_skn,
        verify_mujoco_skin,
    )

    legacy_xml = """
    <mujoco><compiler angle="radian"/>
      <worldbody>
        <body name="Full Body" pos="0 0 1.0">
          <freejoint name="root"/>
          <inertial pos="0 0 0" mass="5" diaginertia="0.1 0.1 0.1"/>
          <body name="sacrum" euler="0 0 0.1">
            <body name="lumbar5" pos="0 0 0.1">
              <joint name="flex" type="hinge" axis="0 1 0"/>
              <inertial pos="0 0 0" mass="2" diaginertia="0.02 0.02 0.02"/>
              <body name="torso" pos="0 0 0.25">
                <body name="head" pos="0 0 0.25">
                  <joint name="neck_pitch" type="hinge" axis="0 1 0"/>
                  <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                </body>
                <body name="clavicle_r" pos="-0.05 0 0.2" euler="0 0 0">
                  <joint name="sc_r" type="hinge" axis="1 0 0"/>
                  <inertial pos="0 0 0" mass="0.5" diaginertia="0.005 0.005 0.005"/>
                  <body name="humerus_r" pos="-0.12 0 0">
                    <joint name="gh_r" type="ball"/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <body name="lunate_r" pos="0 0 -0.4">
                      <joint name="wrist_r" type="hinge" axis="1 0 0"/>
                      <inertial pos="0 0 0" mass="0.2" diaginertia="0.002 0.002 0.002"/>
                      <body name="2proxph_r" pos="0 0 -0.06">
                        <joint name="mcp2" type="hinge" axis="1 0 0"/>
                        <inertial pos="0 0 0" mass="0.05" diaginertia="0.001 0.001 0.001"/>
                        <body name="midph2_r" pos="0 0 -0.03">
                          <joint name="pip2" type="hinge" axis="1 0 0"/>
                          <inertial pos="0 0 0" mass="0.03" diaginertia="0.001 0.001 0.001"/>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    # v0.3 full synthetic model: head +45mm Z, clavicle_r frame rotated 0.35 rad with
    # inverse offset on humerus_r so humerus_r world axes stay unchanged at qpos0 while
    # shifting (+18, +22, -14) mm, midph2_r aliased to 2midph_r, plus 7 cervical bodies.
    cerv_bodies = ""
    close_cerv = ""
    for idx in range(7, 0, -1):
        cerv_bodies += (
            f'<body name="myohead_cerv{idx}" pos="0 0 0.03">'
            f'<joint name="c{idx}_j" type="hinge" axis="0 1 0"/>'
            '<inertial pos="0 0 0" mass="0.1" diaginertia="0.001 0.001 0.001"/>'
        )
        close_cerv += "</body>"

    clav_rot = Rotation.from_euler("xyz", [0.2, -0.25, 0.15])
    clav_q = clav_rot.as_quat(scalar_first=True)
    clav_inv_q = clav_rot.inv().as_quat(scalar_first=True)
    hum_local = clav_rot.inv().apply(np.array([-0.12 + 0.018, 0.022, -0.014]))

    v03_full_xml = f"""
    <mujoco><compiler angle="radian"/>
      <worldbody>
        <body name="Full Body" pos="0 0 1.0">
          <freejoint name="root"/>
          <inertial pos="0 0 0" mass="5" diaginertia="0.1 0.1 0.1"/>
          <body name="sacrum" euler="0 0 0.1">
            <body name="lumbar5" pos="0 0 0.1">
              <joint name="flex" type="hinge" axis="0 1 0" ref="0.05"/>
              <inertial pos="0 0 0" mass="2" diaginertia="0.02 0.02 0.02"/>
              <body name="torso" pos="0 0 0.25">
                <body name="cervical_spine" pos="0 0 0.06"/>
                {cerv_bodies}
                <body name="head" pos="0 0 0.085">
                  <joint name="neck_pitch" type="hinge" axis="0 1 0"/>
                  <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                </body>
                {close_cerv}
                <body name="clavicle_r" pos="-0.05 0 0.2" quat="{" ".join(map(str, clav_q))}">
                  <joint name="sc_r" type="hinge" axis="1 0 0"/>
                  <inertial pos="0 0 0" mass="0.5" diaginertia="0.005 0.005 0.005"/>
                  <body name="humerus_r" pos="{" ".join(map(str, hum_local))}" quat="{" ".join(map(str, clav_inv_q))}">
                    <joint name="gh_r" type="ball"/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <body name="lunate_r" pos="0 0 -0.4">
                      <joint name="wrist_r" type="hinge" axis="1 0 0"/>
                      <inertial pos="0 0 0" mass="0.2" diaginertia="0.002 0.002 0.002"/>
                      <body name="2proxph_r" pos="0 0 -0.06">
                        <joint name="mcp2" type="hinge" axis="1 0 0"/>
                        <inertial pos="0 0 0" mass="0.05" diaginertia="0.001 0.001 0.001"/>
                        <body name="2midph_r" pos="0 0 -0.03">
                          <joint name="pip2" type="hinge" axis="1 0 0"/>
                          <inertial pos="0 0 0" mass="0.03" diaginertia="0.001 0.001 0.001"/>
                        </body>
                      </body>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    v03_simple_xml = f"""
    <mujoco><compiler angle="radian"/>
      <worldbody>
        <body name="Full Body" pos="0 0 1.0">
          <freejoint name="root"/>
          <inertial pos="0 0 0" mass="5" diaginertia="0.1 0.1 0.1"/>
          <body name="sacrum" euler="0 0 0.1">
            <body name="lumbar5" pos="0 0 0.1">
              <joint name="flex" type="hinge" axis="0 1 0" ref="0.05"/>
              <inertial pos="0 0 0" mass="2" diaginertia="0.02 0.02 0.02"/>
              <body name="torso" pos="0 0 0.25">
                <body name="head" pos="0 0 0.295">
                  <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                </body>
                <body name="clavicle_r" pos="-0.05 0 0.2" quat="{" ".join(map(str, clav_q))}">
                  <joint name="sc_r" type="hinge" axis="1 0 0"/>
                  <inertial pos="0 0 0" mass="0.5" diaginertia="0.005 0.005 0.005"/>
                  <body name="humerus_r" pos="{" ".join(map(str, hum_local))}" quat="{" ".join(map(str, clav_inv_q))}">
                    <joint name="gh_r" type="ball"/>
                    <inertial pos="0 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
                    <body name="lunate_r" pos="0 0 -0.4">
                      <joint name="wrist_r" type="hinge" axis="1 0 0"/>
                      <inertial pos="0 0 0" mass="0.2" diaginertia="0.002 0.002 0.002"/>
                    </body>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    m_leg = mujoco.MjModel.from_xml_string(legacy_xml)
    m_full = mujoco.MjModel.from_xml_string(v03_full_xml)
    m_simp = mujoco.MjModel.from_xml_string(v03_simple_xml)

    full_xml_path = tmp_path / "v03_full.xml"
    simp_xml_path = tmp_path / "v03_simple.xml"
    full_xml_path.write_text(v03_full_xml, encoding="utf-8")
    simp_xml_path.write_text(v03_simple_xml, encoding="utf-8")

    d_leg = mujoco.MjData(m_leg)
    d_leg.qpos[:] = m_leg.qpos0
    mujoco.mj_forward(m_leg, d_leg)

    bone_names = [
        "lumbar5",
        "torso",
        "head",
        "clavicle_r",
        "humerus_r",
        "lunate_r",
        "2proxph_r",
        "midph2_r",
    ]
    bids = [m_leg.body(n).id for n in bone_names]
    # Include a co-located UV-seam vertex pair (vertices 2 and 3 share exact XYZ).
    verts = np.array(
        [
            [0.0, 0.0, 1.10],
            [0.0, 0.03, 1.35],
            [0.02, 0.01, 1.48],
            [0.02, 0.01, 1.48],
            [0.0, -0.02, 1.62],
            [-0.06, 0.01, 1.54],
            [-0.17, 0.0, 1.40],
            [-0.17, 0.01, 1.08],
            [-0.18, -0.01, 1.00],
        ],
        dtype=np.float32,
    )
    uvs = np.array(
        [
            [0.1, 0.1],
            [0.2, 0.2],
            [0.3, 0.4],
            [0.8, 0.4],
            [0.5, 0.9],
            [0.4, 0.6],
            [0.6, 0.5],
            [0.7, 0.3],
            [0.75, 0.2],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [[0, 1, 2], [1, 3, 4], [2, 5, 4], [5, 6, 7], [6, 8, 7]], dtype=np.int32
    )
    src_skin = Skin(
        vert=verts,
        texcoord=uvs,
        face=faces,
        bone_names=bone_names,
        bindpos=d_leg.xpos[bids].astype(np.float32),
        bindquat=d_leg.xquat[bids].astype(np.float32),
        vertid=[
            np.array([0], dtype=np.int32),
            np.array([1, 2, 3], dtype=np.int32),
            np.array([2, 3, 4], dtype=np.int32),
            np.array([5], dtype=np.int32),
            np.array([6], dtype=np.int32),
            np.array([7], dtype=np.int32),
            np.array([8], dtype=np.int32),
            np.array([8], dtype=np.int32),
        ],
        vertweight=[
            np.array([1.0], dtype=np.float32),
            np.array([1.0, 0.6, 0.6], dtype=np.float32),
            np.array([0.4, 0.4, 1.0], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            np.array([1.0], dtype=np.float32),
            np.array([0.5], dtype=np.float32),
            np.array([0.5], dtype=np.float32),
        ],
    )
    src_skn_path = save_skn(src_skin, tmp_path / "legacy.skn")
    with pytest.raises(ValueError, match="overwrite"):
        save_skn(src_skin, src_skn_path)

    full_skn = tmp_path / "adapted_full.skn"
    full_glb = tmp_path / "adapted_full.glb"
    full_rep = tmp_path / "adapted_full_report.json"
    cli.main(
        [
            "skin",
            "adapt",
            "--input",
            str(src_skn_path),
            "--model",
            str(full_xml_path),
            "--output",
            str(full_skn),
            "--glb",
            str(full_glb),
            "--report",
            str(full_rep),
            "--verify-mujoco",
        ]
    )
    rep_full_data = json.loads(full_rep.read_text(encoding="utf-8"))
    assert rep_full_data["inverted_faces"] == 0
    assert rep_full_data["uv_seam_max_split_m"] == 0.0
    assert len(rep_full_data["cervical_bones_added"]) == 7
    assert rep_full_data["mjv_parity_error_m"] < 1e-6

    loaded_full = load_skn(full_skn)
    assert "2midph_r" in loaded_full.bone_names
    roundtrip_glb = read_skin_glb(full_glb, m_full)
    np.testing.assert_allclose(roundtrip_glb.vert, loaded_full.vert, atol=1e-6)
    np.testing.assert_allclose(roundtrip_glb.texcoord, loaded_full.texcoord, atol=1e-6)

    # Posed deformation parity against MuJoCo C mjv_updateSkin (including ball + cervical).
    posed_q = m_full.qpos0.copy()
    posed_q[m_full.jnt_qposadr[m_full.joint("c4_j").id]] = 0.2
    gh_adr = m_full.jnt_qposadr[m_full.joint("gh_r").id]
    mujoco.mju_quatIntegrate(
        posed_q[gh_adr : gh_adr + 4], np.array([0.0, 0.35, 0.15]), 1.0
    )
    posed_parity = verify_mujoco_skin(full_skn, m_full, qpos=posed_q[None])
    assert posed_parity["mjv_parity_error_m"] < 1e-6
    d_posed = mujoco.MjData(m_full)
    d_posed.qpos[:] = posed_q
    mujoco.mj_forward(m_full, d_posed)
    np.testing.assert_allclose(
        SkinPose.bind(roundtrip_glb, m_full).vertices(d_posed),
        SkinPose.bind(loaded_full, m_full).vertices(d_posed),
        atol=1e-6,
    )

    # Fold cervical + finger bones onto v03_simple via CLI (both from legacy and from full).
    simp_skn = tmp_path / "adapted_simple.skn"
    simp_rep = tmp_path / "adapted_simple_report.json"
    cli.main(
        [
            "skin",
            "adapt",
            "--input",
            str(src_skn_path),
            "--model",
            str(simp_xml_path),
            "--hierarchy-model",
            str(full_xml_path),
            "--output",
            str(simp_skn),
            "--report",
            str(simp_rep),
            "--verify-mujoco",
        ]
    )
    rep_simp_data = json.loads(simp_rep.read_text(encoding="utf-8"))
    assert rep_simp_data["folded_bones"] == {
        "2proxph_r": "lunate_r",
        "midph2_r": "lunate_r",
    }
    assert rep_simp_data["cervical_bones_added"] == []
    assert rep_simp_data["mjv_parity_error_m"] < 1e-6

    # Folding an already cervical-split skin onto a rigid-neck model preserves torso+head blend.
    folded_from_full, fold_map = fold_skin_bones(
        loaded_full, m_simp, hierarchy_model=m_full
    )
    assert "myohead_cerv4" in fold_map
    assert set(folded_from_full.bone_names) <= {
        m_simp.body(i).name for i in range(1, m_simp.nbody)
    }

    # Verify SOMA config adaptation preserves exact world-space segment rotations even when
    # parent_body (clavicle_r) changes its rest frame and sacrum is inferred from lumbar5!
    legacy_soma_raw = {
        "data_root": str(tmp_path),
        "subject": "S1",
        "checkpoint": str(tmp_path / "ckpt.pth"),
        "body_map": {
            "Hips": {"body": "Full Body", "parent_body": "world"},
            "Spine1": {"body": "lumbar5", "parent_body": "sacrum"},
            "RightShoulder": {"body": "clavicle_r", "parent_body": "torso"},
            "RightArm": {
                "body": "humerus_r",
                "parent_body": "clavicle_r",
                "basis": Rotation.from_euler("xyz", [0.3, -0.4, 0.2])
                .as_matrix()
                .tolist(),
                "rest_rotation": Rotation.from_euler("z", 0.15).as_matrix().tolist(),
            },
        },
        "rest_qpos": m_leg.qpos0.tolist(),
        "root_body": "Full Body",
        "anchor_body": "Full Body",
        "anchor_joint": "Hips",
    }
    legacy_cfg_path = tmp_path / "legacy_soma.json"
    legacy_cfg_path.write_text(json.dumps(legacy_soma_raw), encoding="utf-8")
    adapted_cfg_path = tmp_path / "adapted_soma.json"
    cli.main(
        [
            "skin",
            "adapt-soma-config",
            "--config",
            str(legacy_cfg_path),
            "--model",
            str(full_xml_path),
            "--source-skin",
            str(src_skn_path),
            "--output",
            str(adapted_cfg_path),
        ]
    )
    leg_cfg = soma.SomaConfig.from_json(legacy_cfg_path)
    new_cfg = soma.SomaConfig.from_json(adapted_cfg_path)
    j_names = ("Hips", "Spine1", "RightShoulder", "RightArm")
    j_parents = np.array([-1, 0, 1, 2])

    # Apply the SAME world-space rotation to humerus_r in both legacy and v0.3 models!
    q_leg = m_leg.qpos0.copy()
    q_new = m_full.qpos0.copy()
    world_arm_rot = Rotation.from_rotvec([0.25, -0.35, 0.4])
    # Since humerus_r at qpos0 has identical world orientation in m_leg and m_full,
    # apply the corresponding local ball-joint quaternion in each model.
    d_full0 = mujoco.MjData(m_full)
    d_full0.qpos[:] = m_full.qpos0
    mujoco.mj_kinematics(m_full, d_full0)
    r_hum0_leg = d_leg.xmat[m_leg.body("humerus_r").id].reshape(3, 3)
    r_hum0_new = d_full0.xmat[m_full.body("humerus_r").id].reshape(3, 3)
    np.testing.assert_allclose(r_hum0_leg, r_hum0_new, atol=1e-7)

    local_leg = Rotation.from_matrix(
        r_hum0_leg.T @ world_arm_rot.as_matrix() @ r_hum0_leg
    )
    local_new = Rotation.from_matrix(
        r_hum0_new.T @ world_arm_rot.as_matrix() @ r_hum0_new
    )
    q_leg[m_leg.jnt_qposadr[m_leg.joint("gh_r").id] :][:4] = local_leg.as_quat(
        scalar_first=True
    )
    q_new[m_full.jnt_qposadr[m_full.joint("gh_r").id] :][:4] = local_new.as_quat(
        scalar_first=True
    )
    rot_leg = soma.retarget_rotations(leg_cfg, m_leg, q_leg[None], j_names, j_parents)
    rot_new = soma.retarget_rotations(new_cfg, m_full, q_new[None], j_names, j_parents)
    np.testing.assert_allclose(rot_new, rot_leg, atol=1e-6)
    # Also test adapt_soma_config_dict with explicit source_model.
    direct_dict = adapt_soma_config_dict(legacy_soma_raw, m_full, source_model=m_leg)
    np.testing.assert_allclose(
        direct_dict["body_map"]["RightArm"]["basis"],
        json.loads(adapted_cfg_path.read_text(encoding="utf-8"))["body_map"][
            "RightArm"
        ]["basis"],
        atol=1e-6,
    )
    assert export_skin_glb(loaded_full, m_full, tmp_path / "extra.glb").is_file()


def test_adapt_soma_config_keeps_asset_paths_when_moved(tmp_path):
    model_path = tmp_path / "model.xml"
    model_path.write_text(
        '<mujoco><worldbody><body name="pelvis"><freejoint/><geom size="0.1"/>'
        "</body></worldbody></mujoco>",
        encoding="utf-8",
    )
    config_path = tmp_path / "profiles" / "source.json"
    config_path.parent.mkdir()
    config_path.write_text(
        json.dumps(
            {
                "data_root": "../assets/data",
                "subject": "S2",
                "checkpoint": "../assets/model.pth",
                "conditioning_model": "corrective.npz",
                "body_map": {"Hips": {"body": "pelvis"}},
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "local" / "nested" / "adapted.json"
    cli.main(
        [
            "skin",
            "adapt-soma-config",
            "--config",
            str(config_path),
            "--model",
            str(model_path),
            "--output",
            str(output),
        ]
    )
    source = soma.SomaConfig.from_json(config_path)
    adapted = soma.SomaConfig.from_json(output)
    assert adapted.data_root == source.data_root
    assert adapted.checkpoint == source.checkpoint
    assert adapted.conditioning_model == source.conditioning_model


def _segment_model_xml(articulated: bool) -> str:
    def hinge(name: str, axis: str) -> str:
        return f'<joint name="{name}" axis="{axis}"/>' if articulated else ""

    tetra = "0 0 0  0.006 0 0  0 0.006 0  0 0 0.006"
    return f"""<mujoco><compiler angle="radian"/>
    <asset>
      <mesh name="lesser" vertex="{tetra}"/>
      <mesh name="big" vertex="{tetra}"/>
    </asset>
    <worldbody>
      <body name="lumbar1" pos="0 0 1.2">
        <joint name="l1" axis="0 1 0"/>
        <geom size="0.01"/>
        <body name="lower_chest" pos="0 0 0.03">
          {hinge("t12", "0 1 0")}
          <geom size="0.01"/>
          <body name="mid_chest" pos="0 0 0.15">
            {hinge("mid", "0 1 0")}
            <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
            <site name="rib5_front" pos="0 -0.1 -0.045"/>
            <site name="rib6_front" pos="0.05 -0.08 -0.04"/>
            <site name="rib5_back" pos="0 0.08 0"/>
            <site name="rib7_back" pos="0.03 0.07 -0.0025"/>
          </body>
          <body name="torso" pos="0 0 0.15">
            {hinge("t6", "0 1 0")}
            <geom size="0.01"/>
          </body>
        </body>
      </body>
      <body name="calcn_r" pos="0 0.2 0.07">
        <joint name="subtalar" axis="0 1 0"/>
        <geom size="0.01"/>
        <body name="forefoot_r" pos="0 -0.05 0.02">
          {hinge("midtarsal", "1 0 0")}
          <geom size="0.01"/>
          <body name="toes_r" pos="0 -0.11 -0.02">
            {hinge("mtp", "1 0 0")}
            <geom type="mesh" mesh="lesser" pos="-0.012 -0.045 -0.003"/>
          </body>
          <body name="hallux_r" pos="0.03 -0.115 -0.015">
            {hinge("hallux_mtp", "1 0 0")}
            <geom size="0.005"/>
            <body name="hallux_distal_r" pos="0 -0.045 -0.005">
              {hinge("hallux_ip", "1 0 0")}
              <geom type="mesh" mesh="big" pos="-0.003 -0.02 -0.003"/>
            </body>
          </body>
        </body>
      </body>
    </worldbody>
    </mujoco>"""


def test_skin_adapt_segment_splits_follow_new_bodies(tmp_path):
    from myosuite_soma.skin_adapt import (
        Skin,
        _dense_weights,
        adapt_skin_to_model,
        save_skn,
        verify_mujoco_skin,
    )

    model = mujoco.MjModel.from_xml_string(_segment_model_xml(True))
    rigid = mujoco.MjModel.from_xml_string(_segment_model_xml(False))
    rest = mujoco.MjData(model)
    mujoco.mj_forward(model, rest)
    bones = ["calcn_r", "toes_r", "lumbar1", "torso"]
    ids = [model.body(n).id for n in bones]
    verts = np.array(
        [
            [0.0, 0.22, 0.05],  # heel
            [0.0, 0.08, 0.08],  # metatarsals, anterior to the midtarsal joint
            [-0.01, -0.0, 0.07],  # lesser toe tip
            [0.03, -0.03, 0.065],  # big toe tip
            [0.0, 0.05, 1.29],  # lower ribs
            [0.0, 0.0, 1.36],  # rib 5-7 band, on the oblique plane of its sites
            [0.0, 0.0, 1.50],  # upper chest
            [0.0, 0.0, 1.15],  # lumbar region below T12/L1
        ],
        dtype=np.float32,
    )
    skin = Skin(
        vert=verts,
        texcoord=np.zeros((0, 2), dtype=np.float32),
        face=np.array([[0, 1, 2], [1, 2, 3], [4, 5, 6], [4, 6, 7]], dtype=np.int32),
        bone_names=bones,
        bindpos=rest.xpos[ids].astype(np.float32),
        bindquat=rest.xquat[ids].astype(np.float32),
        vertid=[
            np.array([0, 1], dtype=np.int32),
            np.array([2, 3], dtype=np.int32),
            np.array([4, 7], dtype=np.int32),
            np.array([4, 5, 6], dtype=np.int32),
        ],
        vertweight=[
            np.array([1.0, 1.0], dtype=np.float32),
            np.array([1.0, 1.0], dtype=np.float32),
            np.array([0.5, 1.0], dtype=np.float32),
            np.array([0.5, 1.0, 1.0], dtype=np.float32),
        ],
    )
    adapted, report = adapt_skin_to_model(skin, model)
    assert set(report["segment_bones_added"]) == {
        "forefoot_r",
        "hallux_r",
        "hallux_distal_r",
        "mid_chest",
        "lower_chest",
    }
    assert report["rest_pose_max_error_m"] < 1e-6
    w = _dense_weights(adapted)
    col = {n: i for i, n in enumerate(adapted.bone_names)}
    assert w[0, col["calcn_r"]] > 0.99
    assert w[1, col["forefoot_r"]] > 0.99
    assert w[2, col["toes_r"]] > 0.99
    assert w[3, col["hallux_distal_r"]] > 0.99
    assert w[4, col["lower_chest"]] > 0.99
    assert w[5, col["mid_chest"]] > 0.99
    assert w[6, col["torso"]] > 0.99
    assert w[7, col["lumbar1"]] > 0.99

    # Posed parity with MuJoCo's own skinning across the new joints.
    path = save_skn(adapted, tmp_path / "segments.skn")
    posed = model.qpos0.copy()
    for jname, value in (("midtarsal", 0.3), ("hallux_mtp", -0.8), ("mid", 0.1)):
        posed[model.jnt_qposadr[model.joint(jname).id]] = value
    assert (
        verify_mujoco_skin(path, model, qpos=posed[None])["mjv_parity_error_m"] < 1e-6
    )

    # Rigidly attached segments keep the source weights.
    rigid_skin, rigid_report = adapt_skin_to_model(skin, rigid)
    assert rigid_report["segment_bones_added"] == {}
    assert sorted(rigid_skin.bone_names) == sorted(bones)

    # 3D chest bone-mesh softmax (when lower_chest, mid_chest, and torso all carry
    # visual bone meshes) and surface-geodesic hallux cleft separation (preventing
    # air-gap bleed between the big toe and second toe).
    tetra = "0 0 0  0.004 0 0  0 0.004 0  0 0 0.004"
    mesh_xml = f"""<mujoco><compiler angle="radian"/>
    <asset>
      <mesh name="low_rib" vertex="{tetra}"/>
      <mesh name="mid_rib" vertex="{tetra}"/>
      <mesh name="up_rib" vertex="{tetra}"/>
      <mesh name="emblem" vertex="{tetra}"/>
      <mesh name="lesser" vertex="{tetra}"/>
      <mesh name="big" vertex="{tetra}"/>
    </asset>
    <worldbody>
      <body name="lumbar1" pos="0 0 1.2">
        <joint name="l1" axis="0 1 0"/>
        <geom size="0.01"/>
        <body name="lower_chest" pos="0 0 0.03">
          <joint name="t12" axis="0 1 0"/>
          <geom name="lower_chest_ribs" type="mesh" mesh="low_rib" pos="0 0 0.04" group="0"/>
          <body name="mid_chest" pos="0 0 0.12">
            <joint name="mid" axis="0 1 0"/>
            <geom name="mid_chest_ribs" type="mesh" mesh="mid_rib" pos="0 0 0.0" group="0"/>
          </body>
          <body name="torso" pos="0 0 0.12">
            <joint name="t6" axis="0 1 0"/>
            <geom name="torso_ribs" type="mesh" mesh="up_rib" pos="0 0 0.10" group="0"/>
            <geom name="torso_emblem" type="mesh" mesh="emblem" pos="0 0 0.0" group="0"/>
          </body>
        </body>
      </body>
      <body name="calcn_r" pos="0 0.2 0.07">
        <joint name="subtalar" axis="0 1 0"/>
        <geom size="0.01"/>
        <body name="forefoot_r" pos="0 -0.05 0.02">
          <joint name="midtarsal" axis="1 0 0"/>
          <geom size="0.01"/>
          <body name="toes_r" pos="-0.02 -0.10 -0.02">
            <joint name="mtp" axis="1 0 0"/>
            <geom type="mesh" mesh="lesser" pos="0 -0.02 0"/>
          </body>
          <body name="hallux_r" pos="0.02 -0.10 -0.02">
            <joint name="hallux_mtp" axis="1 0 0"/>
            <geom type="mesh" mesh="big" pos="0 -0.02 0"/>
          </body>
        </body>
      </body>
    </worldbody>
    </mujoco>"""
    m_mesh = mujoco.MjModel.from_xml_string(mesh_xml)
    d_mesh = mujoco.MjData(m_mesh)
    mujoco.mj_forward(m_mesh, d_mesh)
    # Build two toe fingers connected ONLY via a proximal web at y=0.055:
    # vertex 3 sits on the medial wall of the second toe (x=0.005), spatially closer
    # to the hallux bone (15 mm) than to the lesser-toe bone (25 mm), yet
    # topologically attached strictly to the second toe!
    v_mesh = np.array(
        [
            [0.0, 0.0, 1.27],  # 0: lower chest
            [0.0, 0.0, 1.35],  # 1: mid chest (also near torso_emblem which is ignored)
            [0.0, 0.0, 1.45],  # 2: upper chest
            [0.005, 0.03, 0.07],  # 3: 2nd-toe medial wall (Euclidean closer to hallux!)
            [-0.02, 0.03, 0.07],  # 4: 2nd-toe seed (on lesser bone)
            [-0.01, 0.055, 0.07],  # 5: 2nd-toe base
            [0.0, 0.065, 0.07],  # 6: proximal interdigital web
            [0.02, 0.055, 0.07],  # 7: hallux base
            [0.02, 0.03, 0.07],  # 8: hallux seed (on hallux bone)
        ],
        dtype=np.float32,
    )
    f_mesh = np.array(
        [
            [0, 1, 2],
            [3, 4, 5],
            [4, 5, 6],
            [5, 6, 7],
            [6, 7, 8],
        ],
        dtype=np.int32,
    )
    b_mesh = ["torso", "toes_r"]
    bids_m = [m_mesh.body(n).id for n in b_mesh]
    sk_mesh = Skin(
        vert=v_mesh,
        texcoord=np.zeros((0, 2), dtype=np.float32),
        face=f_mesh,
        bone_names=b_mesh,
        bindpos=d_mesh.xpos[bids_m].astype(np.float32),
        bindquat=d_mesh.xquat[bids_m].astype(np.float32),
        vertid=[
            np.array([0, 1, 2], dtype=np.int32),
            np.array([3, 4, 5, 6, 7, 8], dtype=np.int32),
        ],
        vertweight=[
            np.ones(3, dtype=np.float32),
            np.ones(6, dtype=np.float32),
        ],
    )
    ad_mesh, rep_mesh = adapt_skin_to_model(sk_mesh, m_mesh)
    assert "3D chest bone-mesh" in rep_mesh["segment_bones_added"]["mid_chest"]
    assert "surface geodesic" in rep_mesh["segment_bones_added"]["hallux_r"]
    wm = _dense_weights(ad_mesh)
    cm = {n: i for i, n in enumerate(ad_mesh.bone_names)}
    assert wm[0, cm["lower_chest"]] > 0.99
    assert wm[1, cm["mid_chest"]] > 0.99
    assert wm[2, cm["torso"]] > 0.99
    # Vertex 3 is on the 2nd toe along the surface, so geodesic distance keeps it on toes_r!
    assert wm[3, cm["toes_r"]] > 0.99
    assert wm[8, cm["hallux_r"]] > 0.99
