# Reference data

The real-tool regression checks (PRD 0029) read derived volumes of a **reference
subject**. The volumes are not in the repository: they are assets on a dedicated
test-data release tag, downloaded into a local cache and verified against a SHA-256
committed in `__init__.py`. Changed data means a new tag and a new digest, never an
overwritten asset.

Real subject volumes are otherwise never published from this project. These are the
one exception: derivatives of public data released under CC0.

## Golden run: THP0001 (`thp0001-fitted-maps.tar.gz`, tag `test-data-v1`)

Subject `sub-THP0001`, session `THP0001CCF1`, acquisition `GD31`, run 01 of OpenNeuro
dataset [ds000206](https://openneuro.org/datasets/ds000206) ("Traveling Human Phantom"),
released under CC0. The dataset asks that this paper be cited:

> Magnotta VA, Matsui JT, Liu D, Johnson HJ, Long JD, Bolster BD Jr, Mueller BA, Lim K,
> Mori S, Helmer KG, Turner JA, Reading S, Lowe MJ, Aylward E, Flashman LA, Bonett G,
> Paulsen JS. Multicenter reliability of diffusion tensor imaging. *Brain Connectivity*.
> 2012;2(6):345-355. doi:10.1089/brain.2012.0112

The asset is a fitted-maps folder: the subject's FA, tensor, V1, V2, V3, L2 and L3 maps
and the inverse warp and brain mask of a full run, with the maps zeroed outside a slab
of slices around the ROIs. `derive_thp0001.py` makes it and refuses to unless the masked and the
full maps give identical ROI positions and ALPS values.

### Rebuilding it

With MRtrix3 and FSL installed, and the subject's DWI, bvec, bval and JSON sidecar
downloaded from ds000206 into a folder named `sub-THP0001`:

```sh
dti-alps run --subjects RAW/sub-THP0001 --output OUT --method Both
python -m tests.reference_data.derive_thp0001 OUT/sub-THP0001 ASSETS
```

`eddy` is not reproducible bit for bit, so a rebuild is new data: give it a new tag,
commit the SHA-256 the script prints, and regenerate the golden.

### Publishing it

The maintainer publishes the release by hand:

```sh
gh release create test-data-v1 ASSETS/thp0001-fitted-maps.tar.gz \
  --repo rmoskwa/Automated-ALPS-App \
  --title "Test data v1" \
  --notes "Reference data for the regression checks (PRD 0029). Derived from OpenNeuro ds000206 (CC0); see tests/reference_data/README.md. Not an application release." \
  --prerelease
```

`--prerelease` keeps it from becoming the repository's latest release.
