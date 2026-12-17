# Third-party notices

The MIT license in LICENSE applies to the contributors' TrainBisect code and
documentation. Dependencies and external datasets retain their own copyrights
and licenses. TrainBisect does not claim ownership of them.

## Python dependencies

| Component | Role | Upstream license |
| --- | --- | --- |
| NumPy | Required numerical arrays and RNG | BSD-3-Clause |
| PyTorch | Required tensor, training and serialization runtime | BSD-3-Clause; see its bundled notices |
| FastAPI, Pydantic | Optional API server and validation | MIT |
| Uvicorn | Optional ASGI server | BSD-3-Clause |
| torchvision | Optional MNIST and benchmark models | BSD-3-Clause |
| Transformers, Accelerate | Optional Hugging Face integration | Apache-2.0 |
| Matplotlib | Optional benchmark charts | Matplotlib license based on PSF |
| psutil | Optional benchmark process metrics | BSD-3-Clause |
| pytest | Optional testing | MIT |
| HTTPX | Optional API testing | BSD-3-Clause |

Dependency code is resolved separately by pip; it is not vendored into the
TrainBisect wheel or source distribution. The installed dependency distributions
provide their complete license files and any transitive notices. Optional
components are subject to their upstream notices as well.

The release audit inspected installed package metadata and upstream license
files where declared. Modern NumPy distributions also declare bundled 0BSD,
MIT, Zlib and CC0 components; PyTorch distributions declare multiple bundled
licenses, including Apache-2.0, BSD, BSL-1.0, ISC, MIT and Zlib. Their full
distribution notices take precedence over the short primary-license labels above.

## Dashboard and development tools

The repository's dashboard uses React and React DOM (MIT), Axios (MIT), Recharts
(MIT), and Lucide React (ISC). npm resolves these dependencies separately. The
dashboard source and its production bundles are excluded from the Python
distributions. npm dependencies, including build and testing tools, retain their
own licenses. If distributing a compiled dashboard bundle separately, preserve
the dependency notices applicable to that bundle.

The locked development tree also includes Lightning CSS (MPL-2.0) and
caniuse-lite data (CC-BY-4.0), alongside permissively licensed build and test
dependencies. These are installed separately, are not vendored into this
repository, and are excluded from the Python distributions. Preserve their
upstream notices and attribution if redistributing those components.

## Data, benchmark evidence and archived source

MNIST is obtained separately through torchvision when the user explicitly enables
download; the MNIST data is not included in the Python distributions. Consult
the dataset's upstream terms before redistributing it. The packaged seven JSON
benchmark resources are project-generated results, not bundled datasets or
pretrained model weights. No external model weights are included.

Repository notebook source bundles preserve earlier TrainBisect source for
reproducibility and are excluded from the Python distributions. Benchmarks and
comparisons referencing external tools do not relicense those tools. The
release license does not change historical third-party ownership.
