Reducing the geometric complexity (simplification) of the 3D mesh model of the cave using <<Quadric Edge Collapse Decimation>>. 

Input mesh: 
	- File: Cave_Segment1.stl

Simplification procedure:
	- Tool: Meshlab
		- https://www.meshlab.net/#description
	- One-stage simplification
		- Percentage reduction parameter values: 0.5, 0.3, 0.1 
		- Output mesh:
			- File: Cave_Segment1_simplified[50].stl, Cave_Segment1_simplified[30].stl, Cave_Segment1_simplified[10].stl, respectively.
	- Two-stage simplification
		- Percentage reduction parameter values in the 1st stage: 0.3
		- Percentage reduction parameter values in the 2nd stage: 0.1
		- Output mesh:
			- File: Cave_Segment1_simplified[30-10].stl