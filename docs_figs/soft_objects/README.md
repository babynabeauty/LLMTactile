# Soft-object figures

- `softvt_shapes.png`: SoftVTBench's ten deformable objects rebuilt from the initial FEM nodes of their demos
  (`risk_mvp/softvt_shapes.py`; sizes are right, the surfaces are blocky because the nodes are PhysX's coarse hex mesh).
- `softvt_objects_grasped.png`: the ten objects lifted by the XHand in Genesis (`risk_mvp/run_softvt_shapes.sh`, 3.5 N).
- `soft_touch_cue_sweep.png`: the touch cue on a ball with a softened cap (index / middle felt stiffness and the damage
  strain vs the cap's stiffness factor; earlier local-cap design).

The soft objects render untextured (white): they carry no visual cue yet, and Astra has not been asked about them.
