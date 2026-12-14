# POCKET-LINK RESEARCH PLAN

## Objective
Engineer a complete data-communication system between TWO ordinary smartphones kept inside pockets, using ONLY existing internal phone hardware (CPU, GPU, transistors, memory, and permitted built-in components such as magnetometer and haptic/LRA actuator). No cameras, flashlights, screens, speakers, microphones, or external devices/attachments. A server may assist computation but must never relay the communication.

This is the foundational communication medium for HX-241, with the ambition of supporting an internet-like network on top of it. Treat as target architecture, not an achieved result.

## Governing rules (RULEBOOK, C:\xpock\RULEBOOK.md)
- Scientific method mandatory. Every proposed mechanism: (1) falsifiable hypothesis, (2) physical mechanism + assumptions, (3) supporting/contradicting evidence with citations, (4) mathematical/computational model, (5) Python implementation + execution, (6) boundary/sensitivity/failure tests, (7) record code/params/seeds/outputs, (8) classify conclusion: supported / rejected / inconclusive / requiring physical validation.
- No fabricated results, no hardcoded values forcing success, no confusing simulation with real hardware.
- C++ and Fortran 90 are the primary scientific implementation languages; Python is the supporting language. **BLOCKER: no C++/Fortran compiler available in this environment** (verified: g++/gfortran/gcc/clang all absent). Python used for computational investigation until a compiler is available.
- Git is mandatory: preserve all work, commit continuously, never discard failed investigations.
- Distinguish: analytical result / numerical simulation / software test / laboratory experiment / real-world demonstration.

## Candidate mechanisms (investigation space)

### M1 — Magnetic near-field induction (NFMI), car-key/PKE analogy
Transmitter: phone A drives its internal haptic actuator (LRA/ERM voice coil) with modulated current -> oscillating near-field magnetic field. Receiver: phone B's 3-axis magnetometer samples the field. Prior art: MagneComm+ (CPU EMI + magnetometer, ~10 cm / 110 bps), Pulse (solenoid + smartphone magnetometer, 44 bps at 0–0.6 cm), automotive PKE (125 kHz LF magnetic field + 3-axis magnetometer in fob).

### M2 — Capacitive / galvanic body coupling (HBC), water-as-medium
Transmitter: phone A couples an electrical potential to the user's body through its chassis/touch controller through pocket fabric. Body (~60% water, ~0.28 S/m at 10–100 kHz) conducts the signal. Receiver: phone B's chassis senses the body potential. Prior art: galvanic HBC (0.9 kbps–2 Mbps over 4–28 cm with dedicated electrodes), capacitive HBC through clothing (Power-over-Skin UIST'24, pocket TX through fabric), US9218099B2 (touch panel -> body -> device D2D).

### M3 — Hybrid M1 + M2
Combine magnetic near-field and body conduction to improve reliability across pocket orientations.

## Hypothesis register (each gets its own doc + model + tests)
- HYP-01: M1 OOK — LRA coil on/off keying produces detectable B-field at another phone's magnetometer at pocket range.
- HYP-02: M1 AM — amplitude-modulated LRA drive at mechanical resonance produces detectable B-field.
- HYP-03: M2 capacitive — phone chassis-to-body capacitive coupling through clothing injects detectable signal into body.
- HYP-04: M2 galvanic — direct/galvanic body conduction channel between two phones supports data.
- HYP-05: M3 hybrid — combined M1+M2 outperforms either alone across orientations.

## Acceptance criteria (per mechanism)
- Falsifiable hypothesis stated and testable
- Physical mechanism derived from first principles (Maxwell / circuit theory), assumptions enumerated
- Evidence gathered (supporting + contradicting), cited
- Computational model implemented in Python, executed, outputs recorded with seeds/params
- Boundary conditions, sensitivity, convergence, failure cases tested
- Conclusion classified: supported / rejected / inconclusive / requiring physical validation
- All files committed to git, never discarded

## Environment blocker (recorded)
- No C++/Fortran compiler available. Python 3.14.9 + numpy/scipy available. Core models implemented in Python (supporting/computational role per RULEBOOK). C++/Fortran parity to be implemented when a compiler is obtained.

## Progress
- [ ] Branch created (mission/smartphone-pocket-link)
- [ ] Research plan (this file)
- [ ] HYP-01 doc + model + tests + classification
- [ ] HYP-02 doc + model + tests + classification
- [ ] HYP-03 doc + model + tests + classification
- [ ] HYP-04 doc + model + tests + classification
- [ ] HYP-05 hybrid analysis
- [ ] System architecture + link budget
- [ ] Git commits for every file, push verified
