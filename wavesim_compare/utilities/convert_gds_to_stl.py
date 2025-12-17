import json
import gdstk
import trimesh
from shapely.ops import unary_union
from shapely.geometry import Polygon, MultiPolygon

# Function to convert GDS to STL and export material information
def gds_to_stl(gds_file, stl_file=None, meta_file=None, thickness=0.22):
    """
    Args:
        gds_file: path to GDSii file to read from
        stl_file: path to STL file to save
        meta_file: path to JSON to export material information tp
        thickness: Extrude 2D shape to 3D with given thickness in micrometer (μm)
    """

    # Read the GDS file
    gdsii_lib = gdstk.read_gds(gds_file)

    # Extract the top-level cell
    top_cell = gdsii_lib.top_level()[0]

    # Debug information
    print("Cell contents:")
    print(f"Number of polygons: {len(top_cell.polygons)}")
    print(f"Number of paths: {len(top_cell.paths)}")
    print(f"Number of references: {len(top_cell.references)}")

    # Collect polygons and material information
    polygons = []
    materials = {}

    # Process polygons
    for p in top_cell.get_polygons():
        polygons.append(Polygon(p.points))

    # Process paths and convert them to polygons
    for path in top_cell.paths:
        # Convert path to polygon with specified width
        path_polygons = path.to_polygons()
        for points in path_polygons:
            polygons.append(Polygon(points))
        
        # Store material information if available
        if hasattr(path, 'properties') and path.properties and 'material' in path.properties:
            materials[str(path)] = path.properties['material']

    if not polygons:
        print("No polygons found!")
        return

    # Combine all polygons into a single geometry
    combined_geometry = unary_union(polygons)

    # Handle MultiPolygon or single Polygon
    if isinstance(combined_geometry, MultiPolygon):
        geometries_to_extrude = combined_geometry.geoms
    else:
        geometries_to_extrude = [combined_geometry]

    # Extrude polygons to create 3D mesh
    meshes = []
    for geometry in geometries_to_extrude:
        if not geometry.is_valid or geometry.is_empty:
            continue
        try:
            mesh = trimesh.creation.extrude_polygon(geometry, thickness)
            meshes.append(mesh)
            print(f"Created mesh with {len(mesh.vertices)} vertices")
        except ValueError as e:
            print(f"Error processing geometry: {e}")

    # Combine all meshes into one
    if meshes:
        combined_mesh = trimesh.util.concatenate(meshes)
        
        if stl_file is not None:
            # Export the mesh to STL
            combined_mesh.export(stl_file)
            print(f"✓ STL file saved: {stl_file}")
        print(f"  Total: {len(combined_mesh.vertices)} vertices, {len(combined_mesh.faces)} faces")
    else:
        print("No valid meshes were created")

    if meta_file is not None:
        # Export material information to JSON
        with open(meta_file, 'w') as meta:
            json.dump(materials, meta, indent=4)
        print(f"✓ Metadata saved: {meta_file}")

    return combined_mesh

# # Example usage
# # Update the file path to use the GDS file in the parent directory and ignore the samples directory
# gds_to_stl(
#     gds_file='examples/mode_converter.gds',
#     stl_file='examples/mode_converter.stl',
#     meta_file='examples/mode_converter.json',
#     thickness=0.22
# )