# Third-party notices

HydroScope source is MIT licensed. Each dependency remains under its upstream license. The locked versions are listed in [uv.lock](backend/uv.lock) and [package-lock.json](frontend/package-lock.json).

The built frontend includes React, React DOM and Scheduler (MIT), Apache ECharts (Apache 2.0), zrender (BSD 3-Clause), tslib (0BSD), Lucide icons (ISC, with included upstream notices), and the Barlow and IBM Plex Mono fonts (SIL Open Font License 1.1). The build copies the exact upstream license and notice files into its `licenses/` directory.

Principal Python libraries are FastAPI and Pydantic (MIT), plus Starlette, Uvicorn, NumPy, SciPy, pandas, scikit-learn, joblib, threadpoolctl and websockets (BSD family terms). NumPy also includes components under additional permissive terms. The installed packages retain their upstream notices. Downstream redistributors should retain the notices from the exact wheels they bundle.

The replay contains UCI 447 adaptations covered by [DATA_LICENSE.md](DATA_LICENSE.md).
