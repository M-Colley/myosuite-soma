# Portable configuration examples

All asset paths are placeholders relative to each JSON. Obtain release assets
separately and edit the paths in a local copy. No checkpoint, mesh, recording,
policy, token or local machine path is included here.

| File | Scope |
|---|---|
| `soma_elbow.json` | Generic `myoElbow1D6` identity-calibration starting point |
| `soma_s1_elbow_calibrated.json` | Historical S1 / `myoElbowPose1D6MFixed-v0` geometric calibration |
| `soma_s1_fullbody_calibrated.json` | S1 / `myoMimicFullbody-v0`, exact `musclemimic_models==1.0.6` |
| `soma_s1_v03_fullbody.json` | S1 calibration adapted to `myo_sim` v0.3 `myofullbody` (`nq=185`) |
| `soma_s1_v03_fullbody_simple.json` | S1 calibration adapted to `myo_sim` v0.3 `myofullbody_locomotion` (`nq=50`, alias `myofullbody_simple`) |
| `soma_s1_legs_calibrated.json` | S1 / `myoLegWalk-v0` source skeleton |
| `soma_fullbody_ik.json` | IK landmark/objective configuration; not a SOMA asset config |
| `soma_v03_fullbody_ik.json` | IK landmark and objective configuration for `myo_sim` v0.3 `myofullbody` |
| `soma_conditioning_dataset.schema.json` | Numeric paired-data metadata schema; not measured training data |

The S1 numeric fits are model-specific approximations. Preserve subject-specific
rig order and checkpoint pairing. Validate neutral poses and movement sweeps
after any model, subject, asset or calibration change. Full-body and leg profiles
are distinct. Subject fits are not transferable by replacing an asset filename.

`muscle_map` defines a display-color aggregation, not an anatomical muscle-head
identity or a learned activation. Unresolved surfaces retain uniform colors.
Numbered triceps and gastrocnemius surfaces do not establish head assignments.
The historical numerical results and unresolved errors are summarized in
[validation](../validation/REPORT.md).

## Independently fitted S2-S5 profiles

`subjects/S2` through `subjects/S5` each provide `fullbody-raw.json`,
`fullbody-registered.json`, `walking-raw.json` and `walking-registered.json`.
The raw files preserve each subject's independently fitted numeric calibration;
registered files additionally enable the exact experimental field/contact settings
used in the historical eight-case comparison. These are geometry calibrations,
not pretrained networks. Release weights and surfaces are still required.
Their paths point to the repository-root placeholder `local-assets` directory.

Only `data_root` and `checkpoint` were changed from the historical configurations.
[Calibration provenance](../validation/calibration-provenance.json) records
original and portable-file hashes. Registered output worsens some held-out
full-body anchors and retains substantial contact error; select it explicitly
and retain raw comparisons. These profiles are restricted to their named source
models and release subjects, not a general personalized-body fit.

## Standalone `myo_sim` v0.3 notes

Use the `myo_sim-v0.3` source checkout at the pinned commit `81a3a08b`:

```sh
git clone https://github.com/fl0fischer/myo_sim-v0.3 ../myo_sim-v0.3
git -C ../myo_sim-v0.3 checkout --detach 81a3a08b
python -m pip install --no-deps -e ../myo_sim-v0.3
```

The pin is needed because commit `b8c8f23d` deleted `myofullbody_simple`. The examples, the GLB commands and `test_myo_sim_v03_live_models_end_to_end` use that model. Commit `b8b308d9` also deleted the elbow and finger models that MyoSuite 3.1.0 and current `dev` still look for. Remove the pin when MyoSuite no longer looks for the deleted models and this repository no longer uses `myofullbody_simple`. Access to the repository may need an invitation from its owner.

Standalone `myo_sim` v0.3 composed models use `elbow_flexion_r` and `elbow_flexion_l` joint names, and `Full Body` serves as the world-parented free-joint ancestor of `pelvis`. Additionally, glenohumeral shoulders use spherical `gh_joint_r` and `gh_joint_l` ball joints, and `clavicle_r` and `clavicle_l` update their rest orientations on the scapulothoracic ribcage. Therefore, use `soma_v03_fullbody_ik.json` for inverse-kinematics retargeting and `soma_s1_v03_fullbody.json` or `soma_s1_v03_fullbody_simple.json` for SOMA S1 evaluation and rigged GLB skin export. You can adapt S2 through S5 profiles locally via `myosuite-soma skin adapt-soma-config`.
