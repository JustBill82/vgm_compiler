extends SceneTree
## Headless OpenGL3 6-Vista First-Person Walking Simulator Capture of the 512-Foot
## Lovecraft x Gödel-Escher Ultra-Cyclopean Construct!

const OUT_DIR: String = "/home/bill/Documents/Projects/vgm_compiler/projects/lovecraft_cyclopean/stage4_godot_walker"


func _init() -> void:
	call_deferred("_run")


func _run() -> void:
	DirAccess.make_dir_recursive_absolute(OUT_DIR)
	var main_sc := load("res://main.tscn") as PackedScene
	var world: CyclopeanWorld = main_sc.instantiate() as CyclopeanWorld
	root.add_child(world)
	await _wait_frames(6)

	for idx: int in range(world.VISTAS.size()):
		var v: Dictionary = world.VISTAS[idx]
		world.player.set_vista(v["pos"] as Vector3, float(v["yaw"]), float(v["pitch"]), bool(v["fly"]))
		world._apply_vista_hud(idx)
		await _wait_frames(5)
		var slug: String = str(v.get("slug", "vista_%02d" % (idx + 1)))
		await _save_shot("%s.png" % slug)

	print("Captured %d first-person walking sim vistas -> %s" % [world.VISTAS.size(), OUT_DIR])
	quit(0)


func _wait_frames(n: int) -> void:
	for _i: int in range(n):
		await process_frame


func _save_shot(fname: String) -> void:
	await RenderingServer.frame_post_draw
	var img: Image = root.get_texture().get_image()
	img.save_png(OUT_DIR.path_join(fname))
	print("Saved " + fname)
