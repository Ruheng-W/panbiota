"""Optional Orrery single-cell observatory hook."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ._registry import load_backend
from . import schema


def _is_anndata(obj: Any) -> bool:
    return hasattr(obj, "obsm") and hasattr(obj, "obs") and hasattr(obj, "var")


def explore(
    source: str | Path | Any,
    *,
    mode: str = "launch",
    out_dir: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    layout: str | None = None,
    color_by: str | None = None,
    space: str | None = None,
    open_browser: bool = True,
    cache_dir: str | Path | None = None,
    workers: int = 4,
    name: str | None = None,
    **kwargs: Any,
) -> Any:
    """Launch, build, serve, or inspect an interactive Orrery observatory.

    - ``mode="launch"``: opens Orrery on an in-memory ``AnnData``, ``.h5ad`` path, or ``.orrery`` bundle.
    - ``mode="build"``: compiles an ``AnnData`` or ``.h5ad`` into a memory-mapped ``.orrery`` bundle in ``out_dir``.
    - ``mode="serve"``: serves one or more prebuilt ``.orrery`` bundles.
    - ``mode="info"``: returns metadata summary for an ``.h5ad``/``.orrery`` path (or canonical PANBIOTA
      summary for an in-memory ``AnnData``).
    """
    is_ad = _is_anndata(source)
    if mode == "info" and is_ad:
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for mode='info': {', '.join(sorted(kwargs))}")
        return schema.summarize_anndata(source)

    orrery, _, _ = load_backend("explore", caller="pb.explore")

    if is_ad:
        if layout is None and schema.EMBED_KEY in source.obsm:
            layout = schema.EMBED_KEY
        if space is None and schema.LATENT_KEY in source.obsm:
            space = schema.LATENT_KEY
        if color_by is None:
            for cand in (schema.CLUSTER_KEY, schema.SPATIAL_DOMAIN_KEY, schema.PSEUDOTIME_KEY):
                if cand in source.obs.columns:
                    color_by = cand
                    break

    if mode == "launch":
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for mode='launch': {', '.join(sorted(kwargs))}")
        return orrery.launch(
            source,
            host=host,
            port=port,
            layout=layout,
            color_by=color_by,
            space=space,
            open_browser=open_browser,
            cache_dir=cache_dir,
            workers=workers,
            name=name,
        )
    if mode == "build":
        if out_dir is None:
            raise ValueError("`pb.explore(..., mode='build')` requires `out_dir`.")
        build_kwargs = dict(kwargs)
        layouts = build_kwargs.pop("layouts", [layout] if layout is not None else None)
        spaces = build_kwargs.pop("spaces", [space] if space is not None else None)
        return orrery.build(
            source,
            out_dir,
            name=name,
            layouts=layouts,
            spaces=spaces,
            workers=workers,
            **build_kwargs,
        )
    if mode == "serve":
        if is_ad:
            raise TypeError(
                "`mode='serve'` requires a prebuilt `.orrery` bundle path or `Bundle`; "
                "use `mode='launch'` or `mode='build'` for an in-memory AnnData."
            )
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for mode='serve': {', '.join(sorted(kwargs))}")
        return orrery.serve(
            source,
            host=host,
            port=port,
            layout=layout,
            color_by=color_by,
            space=space,
            open_browser=open_browser,
            workers=workers,
        )
    if mode == "info":
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments for mode='info': {', '.join(sorted(kwargs))}")
        return orrery.info(source)
    raise ValueError(f"Unknown explore mode {mode!r}; expected 'launch', 'build', 'serve', or 'info'.")
