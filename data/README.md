# QuickDraw data directory

The raw source and packed arrays are intentionally not included. Run `python data.py prepare --data data` to download the official Sketch-RNN QuickDraw files and build the packed splits. `manifest.json` records the source URL, class order, split counts, and SHA256 values from the VM dataset used for the recorded results; it is metadata, not a data cache.
