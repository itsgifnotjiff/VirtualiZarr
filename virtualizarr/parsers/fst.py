from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from zarr.core.group import GroupMetadata
from zarr.core.metadata import ArrayV3Metadata
from zarr.core.metadata.v3 import RegularChunkGrid
from zarr.dtype import parse_data_type
from zarr.codecs import BloscCodec

from virtualizarr.manifests import (
    ChunkManifest,
    ManifestArray,
    ManifestGroup,
    ManifestStore,
)
from virtualizarr.manifests.manifest import validate_and_normalize_path_to_uri
from virtualizarr.registry import ObjectStoreRegistry


class FSTParser:
    """
    Draft parser for the binary FST file format.
    
    This parser reads the metadata from an FST file and produces a VirtualiZarr ManifestStore,
    mapping the FST data chunks to Zarr chunks without copying the data.
    """

    def __init__(
        self,
        group: str | None = None,
        skip_variables: Iterable[str] | None = None,
        # Add other parser-specific options here (e.g. endianness, specific header options)
    ):
        """
        Parameters
        ----------
        group
            The group within the file to be used as the Zarr root group for the ManifestStore.
        skip_variables
            Variables in the file that will be ignored when creating the ManifestStore.
        """
        self.group = group
        self.skip_variables = set(skip_variables) if skip_variables else set()

    def __call__(
        self,
        url: str,
        registry: ObjectStoreRegistry,
    ) -> ManifestStore:
        """
        Parse the contents of a given FST file to produce a ManifestStore.

        Parameters
        ----------
        url
            The URL of the input FST file (e.g., "s3://bucket/file.fst" or "file:///path/to/file.fst").
        registry
            An ObjectStoreRegistry for resolving urls and reading data.

        Returns
        -------
        ManifestStore
            A ManifestStore which provides a Zarr representation of the parsed FST file.
        """
        
        # 1. Normalize the path/URL
        path = validate_and_normalize_path_to_uri(url, fs_root=Path.cwd().as_uri())
        
        # 2. Open the file to read the header/metadata.
        # Note: In a real implementation, you might use 'registry' to get an ObjectStore
        # to read the first N bytes of the file if it's remote.
        # For this draft, we assume a hypothetical 'read_fst_metadata' function exists.
        
        # Example of how you might use the registry to read bytes if needed:
        # object_store, _ = registry.resolve(path)
        # header_bytes = object_store.get_range(key="", start=0, length=1024) 
        
        fst_metadata = self._read_fst_metadata(path, registry)

        # 3. Construct ManifestArrays for each variable in the FST file
        manifest_arrays: dict[str, ManifestArray] = {}
        
        for var_name, var_info in fst_metadata["variables"].items():
            if var_name in self.skip_variables:
                continue
                
            # Create Zarr Array Metadata (V3)
            # You need to map FST types to Zarr/NumPy types
            zarr_metadata = ArrayV3Metadata(
                shape=var_info["shape"],
                data_type=parse_data_type(np.dtype(var_info["dtype"]), zarr_format=3),
                chunk_grid=RegularChunkGrid(chunk_shape=var_info["chunks"]),
                chunk_key_encoding={"name": "default", "separator": "."},
                fill_value=var_info.get("fill_value", 0),
                codecs=[
                    # Add codecs if the data in FST is compressed (e.g. Blosc, Gzip)
                    # BloscCodec(cname="lz4", clevel=5)
                ],
                dimension_names=var_info.get("dims"),
                attributes=var_info.get("attrs", {}),
            )
            
            # Create ChunkManifest
            # Map each Zarr chunk key (e.g. "0.0.0") to its byte range in the FST file
            chunk_manifest = self._build_chunk_manifest(
                path=path,
                shape=var_info["shape"],
                chunks=var_info["chunks"],
                byte_offsets=var_info["byte_offsets"], # Hypothetical list/array of offsets
                byte_lengths=var_info["byte_lengths"], # Hypothetical list/array of lengths
            )
            
            manifest_arrays[var_name] = ManifestArray(
                metadata=zarr_metadata,
                chunkmanifest=chunk_manifest
            )

        # 4. Construct the ManifestGroup
        # Assuming FST is a flat format (no subgroups), but you can implement nested groups if needed.
        group_metadata = GroupMetadata(attributes=fst_metadata.get("global_attrs", {}))
        
        manifest_group = ManifestGroup(
            arrays=manifest_arrays,
            groups={}, # Subgroups would go here
            attributes=group_metadata.attributes
        )
        
        # 5. Return the ManifestStore
        return ManifestStore(group=manifest_group, registry=registry)

    def _read_fst_metadata(self, path: str, registry: ObjectStoreRegistry) -> dict[str, Any]:
        """
        Internal method to read FST file header and extract metadata.
        
        TODO: Implement actual FST binary parsing here.
        """
        # This is a placeholder structure.
        # In reality, you would read the binary header to populate this.
        return {
            "global_attrs": {"history": "Created by FSTParser"},
            "variables": {
                # Example variable 'temperature'
                "temperature": {
                    "shape": (10, 10),
                    "chunks": (5, 5), # If FST is contiguous, chunks = shape
                    "dtype": "float32",
                    "dims": ("lat", "lon"),
                    "attrs": {"units": "K"},
                    "fill_value": -999.0,
                    # You need to calculate/read these offsets from the file
                    # This example assumes 4 chunks (2x2 grid)
                    "byte_offsets": [100, 200, 300, 400], 
                    "byte_lengths": [100, 100, 100, 100], 
                }
            }
        }

    def _build_chunk_manifest(
        self,
        path: str,
        shape: tuple[int, ...],
        chunks: tuple[int, ...],
        byte_offsets: list[int],
        byte_lengths: list[int]
    ) -> ChunkManifest:
        """
        Helper to build a ChunkManifest from offsets and lengths.
        """
        import itertools
        
        # Calculate grid shape (number of chunks in each dimension)
        grid_shape = tuple(
            int(np.ceil(s / c)) for s, c in zip(shape, chunks)
        )
        
        # Generate all chunk keys (e.g. "0.0", "0.1", "1.0", "1.1")
        # Note: This assumes standard Zarr iteration order (C-order) matches FST storage order
        chunk_indices = itertools.product(*(range(n) for n in grid_shape))
        
        entries = {}
        for i, indices in enumerate(chunk_indices):
            if i >= len(byte_offsets):
                break
                
            key = ".".join(map(str, indices))
            entries[key] = {
                "path": path,
                "offset": byte_offsets[i],
                "length": byte_lengths[i]
            }
            
        return ChunkManifest(entries=entries)
