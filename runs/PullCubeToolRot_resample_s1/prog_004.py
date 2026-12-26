def build_lshape_samples(step):
    xs_h = np.arange(0.005, 0.198, step)
    ys_h = np.linspace(-0.020, 0.020, max(2, int(round(0.040 / step)) + 1))
    ghx, ghy = np.meshgrid(xs_h, ys_h)
    handle_pts = np.column_stack([ghx.ravel(), ghy.ravel()])

    xs_k = np.arange(0.155, 0.198, step)
    ys_k = np.arange(0.025 + step * 0.5, 0.098, step)
    gkx, gky = np.meshgrid(xs_k, ys_k)
    hook_pts = np.column_stack([gkx.ravel(), gky.ravel()])

    return np.vstack([handle_pts, hook_pts])


def subsample_points(arr, max_n):
    n = len(arr)
    if n <= max_n:
        return arr
    idx = np.linspace(0, n - 1, max_n, dtype=int)
    return arr[idx]


def score_lshape_pose(ox, oy, yaw, xy, model_xy):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = xy[:, 0] - ox
    dy = xy[:, 1] - oy
    lx = c * dx + s * dy
    ly = -s * dx + c * dy

    dx1 = np.maximum(0.0, np.maximum(-lx, lx - 0.2))
    dy1 = np.maximum(0.0, np.maximum(-0.025 - ly, ly - 0.025))
    d1_sq = dx1 * dx1 + dy1 * dy1

    dx2 = np.maximum(0.0, np.maximum(0.15 - lx, lx - 0.2))
    dy2 = np.maximum(0.0, np.maximum(-ly, ly - 0.1))
    d2_sq = dx2 * dx2 + dy2 * dy2

    d_pt = np.minimum(np.sqrt(np.minimum(d1_sq, d2_sq)), 0.04)

    mdx = model_xy[:, 0:1] - lx[None, :]
    mdy = model_xy[:, 1:2] - ly[None, :]
    d_mod = np.minimum(np.sqrt(np.min(mdx * mdx + mdy * mdy, axis=1)), 0.04)

    return float(np.mean(d_pt) + 0.6 * np.mean(d_mod))


def coarse_candidates(xy, model_xy, yaws):
    results = []
    for yaw in yaws:
        c = math.cos(yaw)
        s = math.sin(yaw)
        u = c * xy[:, 0] + s * xy[:, 1]
        v = -s * xy[:, 0] + c * xy[:, 1]

        u0_box = 0.5 * (float(np.min(u)) + float(np.max(u))) - 0.100
        v0_box = 0.5 * (float(np.min(v)) + float(np.max(v))) - 0.0375

        u0_cen = float(np.mean(u)) - 0.1204545
        v0_cen = float(np.mean(v)) - 0.0170455

        best_s = 1e9
        best_pose = None
        for u0, v0 in ((u0_box, v0_box), (u0_cen, v0_cen)):
            ox = c * u0 - s * v0
            oy = s * u0 + c * v0
            sc = score_lshape_pose(ox, oy, float(yaw), xy, model_xy)
            if sc < best_s:
                best_s = sc
                best_pose = (ox, oy, float(yaw))
        results.append((best_s, best_pose))
    results.sort(key=lambda item: item[0])
    return results


def refine_pose(init_pose, xy, model_xy):
    ox, oy, yaw = init_pose
    best_s = score_lshape_pose(ox, oy, yaw, xy, model_xy)

    scales = [
        (0.010, 0.040),
        (0.005, 0.020),
        (0.0025, 0.010),
        (0.0012, 0.005),
        (0.0006, 0.0025),
        (0.0003, 0.0012),
    ]
    dirs = []
    for ix in (-1, 0, 1):
        for iy in (-1, 0, 1):
            for ia in (-1, 0, 1):
                if ix != 0 or iy != 0 or ia != 0:
                    dirs.append((ix, iy, ia))

    for p_step, a_step in scales:
        for iter_idx in range(8):
            improved = False
            cand_best = (ox, oy, yaw)
            cand_score = best_s
            for ix, iy, ia in dirs:
                nx = ox + ix * p_step
                ny = oy + iy * p_step
                na = yaw + ia * a_step
                sc = score_lshape_pose(nx, ny, na, xy, model_xy)
                if sc < cand_score - 1e-9:
                    cand_score = sc
                    cand_best = (nx, ny, na)
                    improved = True
            if improved:
                ox, oy, yaw = cand_best
                best_s = cand_score
            else:
                break

    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
    return best_s, (ox, oy, yaw)


def fit_tool_from_points(pts):
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) < 10:
        return None
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 10:
        return None

    med_xy = np.median(pts[:, :2], axis=0)
    rad = np.linalg.norm(pts[:, :2] - med_xy, axis=1)
    pts = pts[rad < 0.35]
    if len(pts) < 10:
        return None

    z_top = float(np.percentile(pts[:, 2], 95))
    oz = 0.025 if abs(z_top - 0.05) < 0.02 else (z_top - 0.025)

    top_mask = pts[:, 2] >= (z_top - 0.012)
    xy_all = pts[top_mask, :2] if int(np.sum(top_mask)) >= 30 else pts[:, :2]

    xy_coarse = subsample_points(xy_all, 220)
    xy_fine = subsample_points(xy_all, 500)
    model_coarse = build_lshape_samples(0.022)
    model_fine = build_lshape_samples(0.014)

    yaws = np.linspace(-math.radians(70.0), math.radians(70.0), 71)
    cands = coarse_candidates(xy_coarse, model_coarse, yaws)

    if cands[0][0] > 0.015:
        yaws_full = np.linspace(-math.pi, math.pi, 181)
        cands = coarse_candidates(xy_coarse, model_coarse, yaws_full)

    seeds = [cands[0][1]]
    for sc, pose in cands[1:]:
        diff = abs(math.atan2(math.sin(pose[2] - seeds[0][2]), math.cos(pose[2] - seeds[0][2])))
        if diff > 0.15:
            seeds.append(pose)
            break

    best_s = 1e9
    best_pose = seeds[0]
    for seed in seeds:
        sc, pose = refine_pose(seed, xy_fine, model_fine)
        if sc < best_s:
            best_s = sc
            best_pose = pose

    ox, oy, yaw = best_pose
    return np.array([ox, oy, oz], dtype=float), float(yaw)


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz = np.asarray(cube_res[0], dtype=float)
    else:
        cube_xyz = np.array([0.2, 0.0, 0.02], dtype=float)
    ctx['cube_xyz'] = cube_xyz

    pts = robot.color_points('red')
    fit = fit_tool_from_points(pts)
    if fit is not None:
        tool_xyz, tool_yaw = fit
    else:
        red_res = robot.find_color('red')
        tool_xyz = np.asarray(red_res[0], dtype=float)
        tool_yaw = float(red_res[1])

    ctx['tool_xyz'] = tool_xyz
    ctx['tool_yaw'] = tool_yaw


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = ctx['tool_yaw']

    grasp_lx = 0.035
    gx = float(tool_xyz[0] + grasp_lx * math.cos(tool_yaw))
    gy = float(tool_xyz[1] + grasp_lx * math.sin(tool_yaw))
    gz = float(tool_xyz[2])

    ctx['grasp_lx'] = grasp_lx
    ctx['tool_z'] = gz

    robot.open()
    robot.move(np.array([gx, gy, gz + 0.12]), tool_yaw)
    robot.move(np.array([gx, gy, gz]), tool_yaw)
    robot.close()
    robot.move(np.array([gx, gy, gz + 0.12]), tool_yaw)


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    grasp_lx = ctx.get('grasp_lx', 0.035)
    gz = ctx.get('tool_z', 0.025)

    base_x = -0.615
    base_y = 0.0
    dx = float(cube_xyz[0]) - base_x
    dy = float(cube_xyz[1]) - base_y
    pull_yaw = math.atan2(dy, dx)

    ux = math.cos(pull_yaw)
    uy = math.sin(pull_yaw)
    vx = -uy
    vy = ux

    z_hover = gz + 0.12
    z_pull = gz + 0.005

    candidates = [
        (0.105, 0.055),
        (0.115, 0.055),
        (0.122, 0.055),
    ]

    chosen_lx, chosen_ly = candidates[0]
    chosen_xy = None
    for lx_h, ly_h in candidates:
        tx = float(cube_xyz[0]) - (lx_h - grasp_lx) * ux - ly_h * vx
        ty = float(cube_xyz[1]) - (lx_h - grasp_lx) * uy - ly_h * vy
        ok = robot.move(np.array([tx, ty, z_hover]), pull_yaw)
        if ok:
            chosen_lx = lx_h
            chosen_ly = ly_h
            chosen_xy = np.array([tx, ty], dtype=float)
            break

    if chosen_xy is None:
        lx_h, ly_h = candidates[-1]
        tx = float(cube_xyz[0]) - (lx_h - grasp_lx) * ux - ly_h * vx
        ty = float(cube_xyz[1]) - (lx_h - grasp_lx) * uy - ly_h * vy
        chosen_xy = np.array([tx, ty], dtype=float)

    robot.move(np.array([chosen_xy[0], chosen_xy[1], z_pull]), pull_yaw)

    ctx['hook_tcp_xy'] = chosen_xy
    ctx['pull_yaw'] = pull_yaw
    ctx['z_pull'] = z_pull
    ctx['lx_hook'] = chosen_lx
    ctx['ly_hook'] = chosen_ly


def pull(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    start_xy = ctx['hook_tcp_xy']
    pull_yaw = ctx['pull_yaw']
    z_pull = ctx['z_pull']
    lx_hook = ctx.get('lx_hook', 0.105)

    base_x = -0.615
    base_y = 0.0
    ux = math.cos(pull_yaw)
    uy = math.sin(pull_yaw)

    d_cube = math.hypot(float(cube_xyz[0]) - base_x, float(cube_xyz[1]) - base_y)
    d_hook_start = d_cube + (0.15 - lx_hook)
    d_target_cube = 0.46
    d_hook_end = d_target_cube + 0.02
    pull_dist = max(0.0, d_hook_start - d_hook_end)

    step_size = 0.04
    n_steps = max(1, int(math.ceil(pull_dist / step_size)))
    last_xy = start_xy.copy()

    for step_idx in range(1, n_steps + 1):
        s = pull_dist * (step_idx / float(n_steps))
        tx = float(start_xy[0]) - s * ux
        ty = float(start_xy[1]) - s * uy
        ok = robot.move(np.array([tx, ty, z_pull]), pull_yaw)
        if not ok:
            break
        last_xy = np.array([tx, ty], dtype=float)

    robot.move(np.array([last_xy[0], last_xy[1], z_pull + 0.10]), pull_yaw)