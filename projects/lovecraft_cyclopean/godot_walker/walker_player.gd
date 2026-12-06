class_name WalkerPlayer
extends CharacterBody3D
## First-Person 1:1 Human-Scale (1.75m eye height) Lovecraftian Architecture Walking Simulator.
## Controls:
##   WASD      — Walk (8 m/s) / Shift Sprint (20 m/s)
##   Space     — Jump (or ascend in Fly mode) / C or Ctrl descend in Fly mode
##   F         — Toggle Escher Fly-Inspect Mode (42 m/s free-flight around 156m spires & inverted stairs!)
##   1..6      — Teleport between 6 signature architectural scale & Gödel/Escher vistas
##   H         — Toggle citation HUD | Esc — Release/Capture mouse

@export var walk_speed: float = 9.0
@export var sprint_speed: float = 22.0
@export var fly_speed: float = 44.0
@export var jump_velocity: float = 7.5
@export var mouse_sens: float = 0.0022

var head: Node3D
var cam: Camera3D
var fly_mode: bool = false
var _yaw: float = 0.0
var _pitch: float = 0.0
var _gravity: float = 18.0


func _ready() -> void:
	# Exact human 1.75m eye height so 156m (512-foot!) cyclopean towers tower authentically overhead!
	var col := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = 0.42
	cap.height = 1.80
	col.shape = cap
	col.position = Vector3(0.0, 0.90, 0.0)
	add_child(col)

	head = Node3D.new()
	head.name = "Head"
	head.position = Vector3(0.0, 1.75, 0.0)
	add_child(head)

	cam = Camera3D.new()
	cam.name = "Camera3D"
	cam.fov = 76.0
	cam.near = 0.15
	cam.far = 1800.0
	cam.current = true
	head.add_child(cam)

	floor_max_angle = deg_to_rad(52.0)
	floor_snap_length = 0.85


func set_vista(pos: Vector3, yaw_deg: float, pitch_deg: float, enable_fly: bool = false) -> void:
	global_position = pos
	_yaw = deg_to_rad(yaw_deg)
	_pitch = deg_to_rad(pitch_deg)
	fly_mode = enable_fly
	velocity = Vector3.ZERO
	rotation.y = _yaw
	if head != null:
		head.rotation.x = _pitch


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton and (event as InputEventMouseButton).pressed:
		if Input.get_mouse_mode() != Input.MOUSE_MODE_CAPTURED:
			Input.set_mouse_mode(Input.MOUSE_MODE_CAPTURED)
	elif event is InputEventMouseMotion and Input.get_mouse_mode() == Input.MOUSE_MODE_CAPTURED:
		var mm: InputEventMouseMotion = event as InputEventMouseMotion
		_yaw -= mm.relative.x * mouse_sens
		_pitch = clampf(_pitch - mm.relative.y * mouse_sens, deg_to_rad(-86.0), deg_to_rad(86.0))
		rotation.y = _yaw
		if head != null:
			head.rotation.x = _pitch
	elif event is InputEventKey and (event as InputEventKey).pressed and not (event as InputEventKey).echo:
		var kc: Key = (event as InputEventKey).physical_keycode
		if kc == KEY_ESCAPE:
			Input.set_mouse_mode(Input.MOUSE_MODE_VISIBLE)
		elif kc == KEY_F:
			fly_mode = not fly_mode
			velocity = Vector3.ZERO


func _physics_process(delta: float) -> void:
	var ix: float = (1.0 if Input.is_physical_key_pressed(KEY_D) else 0.0) - (1.0 if Input.is_physical_key_pressed(KEY_A) else 0.0)
	var iz: float = (1.0 if Input.is_physical_key_pressed(KEY_S) else 0.0) - (1.0 if Input.is_physical_key_pressed(KEY_W) else 0.0)
	var sprint: bool = Input.is_physical_key_pressed(KEY_SHIFT)

	if fly_mode:
		var basis_cam: Basis = head.global_transform.basis if head != null else global_transform.basis
		var dir: Vector3 = (basis_cam.x * ix + basis_cam.z * iz)
		if Input.is_physical_key_pressed(KEY_SPACE):
			dir.y += 1.0
		if Input.is_physical_key_pressed(KEY_C) or Input.is_physical_key_pressed(KEY_CTRL):
			dir.y -= 1.0
		if dir.length_squared() > 0.001:
			dir = dir.normalized()
		global_position += dir * (fly_speed * (2.2 if sprint else 1.0)) * delta
		return

	var horiz: Vector3 = (transform.basis.x * ix + transform.basis.z * iz)
	if horiz.length_squared() > 0.001:
		horiz = horiz.normalized()
	var spd: float = sprint_speed if sprint else walk_speed
	velocity.x = horiz.x * spd
	velocity.z = horiz.z * spd

	if not is_on_floor():
		velocity.y -= _gravity * delta
	elif Input.is_physical_key_pressed(KEY_SPACE):
		velocity.y = jump_velocity

	move_and_slide()
	# Fall-out-of-world safety respawn if player drops below the basalt plain
	if global_position.y < -10.0:
		global_position = Vector3(0.0, 2.0, 210.0)
		velocity = Vector3.ZERO
