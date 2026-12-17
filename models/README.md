# Model weights

This folder receives the weights after `python download_weights.py` (or after unpacking the weight archive of the Zenodo data
record into the repository folder by hand):

- `main/`: main model (18 scaffolds), with the scaffold-profile calibration, the band calibration, the recognition ceiling of each
  scaffold and the applicability-domain references;
- `auxiliary/`: auxiliary model (alkaloid, quinone, betalain and phyllobilin scaffolds; chlorophyll and carotenoid);
- `pigment_free_embedding/`: similarity that ignores leaf pigments.

The weights (about 820 MB) are not stored in the repository.
