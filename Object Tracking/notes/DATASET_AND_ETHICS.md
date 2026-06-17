# Dataset, Licensing, and Ethics

## Dataset

This class uses Oxford Town Centre, a real pedestrian detection and tracking dataset. It contains a street CCTV video and frame-level annotations for people.

It is a good teaching dataset because it includes:

- crowded pedestrian movement
- occlusion
- small objects
- repeated identities across frames
- real annotation format conversion
- enough data to train and evaluate a model

## Why It Is Not a Toy Dataset

Toy datasets often contain clean images with simple labels. This dataset is closer to production reality:

- camera angle is fixed but challenging
- pedestrians are small and partially occluded
- bounding boxes are imperfect
- tracking requires preserving identity over time
- preprocessing is required before training

## Ethics Note for Instructors

Oxford Town Centre has known privacy and consent concerns because it is public CCTV footage. Present this openly. Do not use this class to teach facial recognition or identity profiling.

Recommended classroom framing:

- Use only for education and research.
- Discuss dataset provenance before model training.
- Do not claim consent was obtained from every person in the footage.
- Avoid exporting cropped faces or building biometric systems.
- Use it to teach responsible dataset evaluation, not just model accuracy.

## References

- Academic Torrents: https://academictorrents.com/details/35e83806d9362a57be736f370c821960eb2f2a01
- Papers With Code: https://paperswithcode.com/dataset/oxford-town-center
- Exposing.ai dataset discussion: https://exposing.ai/oxford_town_centre/
