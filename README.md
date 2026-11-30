# Sport Cub S2 Motion-Capture Flight Dataset

Flight data of a 63 g HobbyZone Sport Cub S2 flown manually in the Purdue UAS Research and Test (PURT)
indoor facility. The pose comes from a Qualisys motion-capture system at 240 Hz, and the pilot commands
are recorded alongside it. Nothing is measured on board. The dataset accompanies the paper

> D. Bansal, W. Sribunma, S. Brunswicker, J. Goppert, "6DOF System Identification of a Sub-100 g
> Fixed-Wing UAV Using Motion-Capture Measurements," AIAA SciTech Forum, 2027.

It contains nine flight records of three airframes of the same type, 668 s of manual-mode flight in total.
Each record comes as a raw ROS 2 bag and as a processed 60 Hz record, together with the frozen
training/validation/test split used in the paper and the scripts that turn the bags into the processed
records.

## Contents

```text
├── processed/
│   ├── records/        <ID>.npz (60 Hz record), <ID>.diagnostics.json, manifest.json
│   └── split.json      frozen training / validation / test blocks
├── processing/         bag -> processed record scripts, split check, requirements.txt
└── Release v1.0        raw bags: <ID>.zip (bag folder with .mcap + metadata.yaml), MANIFEST.json
```

The processed records are all most users need. The raw bags are attached to the
[release](../../releases) and are needed only to re-run the processing.

## Records

| record | airframe | manual-mode content | runs | used [s] | blocks | train [s] | held out [s] | bag |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `A1_free` | A | free maneuvering, all four channels | 25 | 112.2 | 26 | 91.9 | 19.7 | 127 MB |
| `A2_free` | A | free maneuvering | 21 | 100.1 | 21 | 72.8 | 27.2 | 67 MB |
| `A3_free` | A | free maneuvering with quiet segments | 19 | 90.3 | 19 | 56.3 | 34.1 | 73 MB |
| `B1_circuit` | B | trimmed circuits | 5 | 44.4 | 7 | 30.8 | 12.6 | 56 MB |
| `B2_circuit` | B | trimmed circuits with throttle changes | 12 | 204.9 | 24 | 146.6 | 52.2 | 77 MB |
| `B3_circuit` | B | single circuit segment | 1 | 7.7 | 1 | 7.7 | 0 | 47 MB |
| `C1_elevator` | C | elevator and aileron inputs | 15 | 55.9 | 15 | 42.0 | 14.0 | 97 MB |
| `C2_throttle` | C | throttle inputs | 8 | 33.2 | 8 | 25.6 | 7.6 | 134 MB |
| `C3_rudder` | C | rudder inputs | 4 | 19.6 | 4 | 16.1 | 3.5 | 98 MB |
| **total** | | | **110** | **668.3** | **125** | **489.8** | **171.0** | **778 MB** |

*Used* is the total length of the gated manual-mode runs. The block totals are 7.5 s shorter because of the
0.5 s guards between blocks. The held-out blocks are divided into validation (83.1 s) and test (88.0 s).

A record is named by its airframe letter and a number, followed by a tag that names the content of its
manual-mode segments. Each bag is the complete recording of one flight, including takeoff, landing and any
time spent in the receiver's stabilized mode. Only the manual-mode segments are used in the paper.
`manifest.json` gives the SHA-256 of every record and bag, the clock-recovery jitter and the tracked fraction of each record.

**Aircraft.** Mass 0.063 kg, span 0.617 m, wing area 0.0555 m², mean chord 0.090 m. The inertia
estimate is I_xx, I_yy, I_zz = 6.9, 6.0, 12.5 × 10⁻⁴ kg m² and I_xz = 0.35 × 10⁻⁴ kg m². Maximum
surface deflections at full stick are 23° (elevator), 25° (aileron) and 30° (rudder).

## Raw bags (release assets)

Each zip holds one bag folder (`<ID>/<ID>_0.mcap` and `metadata.yaml`, ROS 2 Jazzy, MCAP storage).
The processing reads three topics:

| topic | type | content |
|---|---|---|
| `/cub1/odom` | `nav_msgs/Odometry` | motion-capture pose of the rigid body (ENU/FLU), nominally one message per camera frame |
| `/cub1/joy` | `sensor_msgs/Joy` | pilot stick commands |
| `/cub1/joy_serial_status` | `std_msgs/UInt16MultiArray` | channel values sent to the transmitter; channel 5 is the flight-mode switch (above 1500 = stabilized) |

The other topics in the bags (`/tf`, `/cub1/pose`, `/cub1/markers`, `/cub1/status`, `/cub1/joy_throttle`)
are recorded but not used.

## Processed records

Each `processed/records/<ID>.npz` holds the full record on a 60 Hz grid:

| array | shape | meaning |
|---|---|---|
| `time_s`, `frame` | (T,) | sample time [s] and camera frame index |
| `x` | (T, 13) | NED position [m], body velocity u, v, w [m/s], attitude quaternion (w, x, y, z), body rates p, q, r [rad/s] |
| `euler` | (T, 3) | roll, pitch, yaw [rad] |
| `u_cmd` | (T, 4) | stick commands (throttle, elevator, aileron, rudder): mean of the held stick over each 60 Hz interval; throttle in [0, 1], the others in [−1, 1] |
| `u_cmd_hold` | (T, 4) | held stick value at each sample |
| `flight_mode`, `mode_changes_in_interval` | (T,) | 0 = manual, 1 = stabilized; mode change inside the interval |
| `mocap_tracked` | (T,) | 1 = rigid body tracked |
| `v_dot_b_w25`, `omega_dot_b_w25` (and `_w49`) | (T, 3) | analytic body accelerations from the 25- (49-) frame local cubic; `accel_complete_*` = fit window complete |
| `x_causal`, `euler_causal`, `causal_tracked` | | one-sided (causal) reconstruction |
| `manual_gate`, `manual_runs`, `manual_run_mask` | | manual-mode gate and its runs (start, stop sample indices) |
| `clock_suspect` | (T,) | samples rejected by the clock check (none in these records) |

**Processing.** The 240 Hz camera frame clock is recovered from the message stream. Position and attitude
are fitted with a sliding 25-frame local cubic, and body velocity and rates are its analytic derivatives;
no low-pass filter is applied. **Manual-mode gate:** receiver in manual mode, rigid body tracked,
1.5 < V < 14 m/s, no mode change within the interval, runs of at least 3 s.

**Conventions.** NED/FRD axes, with φ > 0 right wing down. The body axes are those of the motion-capture
rigid body, defined with the aircraft resting on its gear, about 5° nose up from the fuselage line. Angle
of attack and pitch attitude are expressed in this frame. The commands are the pilot sticks, upstream of
the receiver. The receiver's rate-gyro feedback is active even in manual mode, and surface deflections
are not measured.

## Split

`processed/split.json` lists 125 blocks, cut from the manual-mode runs. Blocks are 3–10 s long with a 0.5 s
guard between neighbours. Each block is labeled by the stick-rate RMS of its four commands:
- single channel (`elevator`, `aileron`, `rudder`, `throttle`) if the most active channel exceeds the next by a factor of 1.8;
- `quiet` if no channel exceeds 0.6 1/s;
- `mixed` (multichannel) otherwise.

Of each airframe's blocks with a given label, 25 % were held out, evenly spaced in time and assigned
alternately to test and validation. The split was frozen before any fitting: training 94 blocks (489.8 s),
validation 14 (83.1 s), test 17 (88.0 s).

| | elevator | aileron | rudder | throttle | mixed | quiet | total |
|---|---|---|---|---|---|---|---|
| train | 7 (28.7 s) | 5 (18.1 s) | 4 (15.2 s) | 6 (26.7 s) | 67 (379.3 s) | 5 (21.9 s) | 94 (489.8 s) |
| held out | 2 (7.8 s) | 2 (6.2 s) | 1 (3.5 s) | 1 (3.5 s) | 23 (136.4 s) | 2 (13.7 s) | 31 (171.0 s) |

Each block gives the record, the start and stop sample indices (`[start, stop)` on the 60 Hz grid), the
airframe, the label and the role (`train`, `validation` or `test`).

```python
import json, numpy as np
split = json.load(open("processed/split.json"))
rec = {}
for blk in split["blocks"]:
    if blk["role"] != "train":
        continue
    d = rec.setdefault(blk["record"], np.load(f"processed/records/{blk['record']}.npz"))
    s, e = blk["start"], blk["stop"]
    x, u = d["x"][s:e], d["u_cmd"][s:e]      # states and commands of one training block
```

## Reproducing the processed records

```bash
pip install -r processing/requirements.txt
# download the release zips and unzip them into rosbags/  (rosbags/A1_free/A1_free_0.mcap, ...)
python processing/build_manual_dataset.py          # writes outputs/records/, identical to processed/records/
python processing/make_split.py                    # checks processed/split.json against its rules
```

## License

The data are released under the Creative Commons Attribution 4.0 International License (CC BY 4.0,
`LICENSE`). Please cite the paper above when you use them. The scripts in `processing/` are released under
the Apache License 2.0 (`processing/LICENSE`). Copyright 2026 CogniPilot Foundation and PURT Lab, Purdue University.
