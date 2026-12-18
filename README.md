# atomipy topology generator

The **atomipy topology generator** is a powerful web-based application designed to automate the complex process of atom typing and molecular topology generation for mineral and material systems. 

Powered by the [**atomipy**](https://github.com/mholmboe/atomipy) core library, this tool provides a streamlined interface for preparing structures for molecular dynamics (MD) simulations using the **MINFF** and **CLAYFF** forcefields.

> 🌐 **Live app:** [**topology.atomipy.io**](https://topology.atomipy.io) — also reachable via [**atomipy.io/topology**](https://atomipy.io/topology).

---

## 🚀 Key Features

- **Automated Atom Typing**: Intelligent assignment of atom types and partial charges based on local coordination environments for the MINFF and CLAYFF forcefields.
- **Multi-Format Support**: Import structures from **PDB**, **GRO**, **XYZ**, and **CIF/mmCIF/mcif** files (CIF/mmCIF requires the `gemmi` dependency).
- **Topology Export**: Generate ready-to-use topology files for:
  - **GROMACS** (`.itp`)
  - **LAMMPS** (`.data`)
  - **CHARMM / NAMD / OpenMM** (`.psf`)
- **Performance Optimized**: Specifically engineered to handle large systems (tested up to 50,000+ atoms), with typical processing times between 10-15 minutes for complex minerals.
- **Crystallographic Awareness**: Full support for both orthogonal and triclinic simulation cells with periodic boundary conditions (PBC).

A GROMACS topology generated here will make `gmx grompp` note that a number of atoms "are not bound by a potential or constraint". This is expected for a mineral: the check counts only two-atom interactions, so the O-M-O and M-O-H angles that hold the metals and the bridging oxygens are not counted. It is a note rather than a warning and needs no `-maxwarn`. See the [MINFF README](https://github.com/mholmboe/minff#the-grompp-note-about-atoms-not-bound-by-a-potential).

---

## 🛠️ Technology Stack

- **Backend**: Flask (Python 3.11+)
- **Analysis Engine**: `atomipy` core package
- **Frontend**: Modern HTML5/CSS with a responsive design
- **Deployment**: Containerized (Docker) for **Google Cloud Run** (an `app.yaml` for Google App Engine is also included).

---

## 💻 Local Setup

### Running with Docker (Recommended)

The easiest way to run the generator locally is using the provided `Dockerfile`:

```bash
# Build the image
docker build -t atomipy-topology-generator .

# Run the container
docker run -p 5001:5001 -e PORT=5001 atomipy-topology-generator
```

Access the app at `http://localhost:5001`.

### Running with Python

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the Server**:
   ```bash
   python app.py
   ```

### Processing Mode

By default, the app runs topology generation in **background mode** and the frontend uses long-poll status
requests to keep progress updates live during processing.

- `ATOMIPY_PROCESS_INLINE=false` (default, recommended for live progress UI)
- `ATOMIPY_PROCESS_INLINE=true` (forces inline processing in the upload request)

---

## 📂 Project Structure

- `app.py`: The main Flask application and API logic.
- `atomipy/`: The core library providing the analysis and topology generation engine.
- `templates/`: HTML structures and page layouts.
- `static/`: CSS styling, brand assets, and client-side scripts.
- `uploads/` / `results/`: Temporary storage for user-uploaded structures and generated bundles.

> **⚠️ Data retention:** Results can only be downloaded right after they are generated. Nothing is retained server-side — there is no database or persistent storage — so results cannot be retrieved later and must be downloaded and kept as your own local copy immediately.

---

## 📄 License & Credits

Developed by **M. Holmboe**. 

This application is built upon the research and development of the `atomipy` Python toolbox, which was inspired by the original MATLAB [**atom**](https://github.com/mholmboe/atom) library.

For the core engine source and advanced Python API usage, visit the [**atomipy repository**](https://github.com/mholmboe/atomipy).
