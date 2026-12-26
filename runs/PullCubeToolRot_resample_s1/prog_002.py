def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def tool_to_world(origin, yaw, lx, ly, z):
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array([
        origin[0] + c * lx - s * ly,
        origin[1] + s * lx + c * ly,
        z,
    ], dtype=float)


def fit_tool_score(xy, theta, pct_lo, pct_hi, perim_w):
    c = math.cos(-theta)
    s = math.sin(-theta)
    rx = c * xy[:, 0] - s * xy[:, 1]
    ry = s * xy[:, 0] + c * xy[:, 1]
    x0, x1 = np.percentile(rx, [pct_lo, pct_hi])
    y0, y1 = np.percentile(ry, [pct_lo, pct_hi])
    ox = 0.5 * (x0 + (x1 - 0.20))
    oy = 0.5 * ((y0 + 0.025) + (y1 - 0.10))
    tx = rx - ox
    ty = ry - oy
    dxh = np.maximum(0.0, np.maximum(-tx, tx - 0.20))
    dyh = np.maximum(0.0, np.maximum(-0.025 - ty, ty - 0.025))
    d2h = dxh * dxh + dyh * dyh
    dxk = np.maximum(0.0, np.maximum(0.15 - tx, tx - 0.20))
    dyk = np.maximum(0.0, np.maximum(-0.025 - ty, ty - 0.10))
    d2k = dxk * dxk + dyk * dyk
    d2 = np.minimum(d2h, d2k)
    sx = x1 - x0
    sy = y1 - y0
    bb_err = (sx - 0.20) ** 2 + (sy - 0.125) ** 2
    score = float(np.mean(d2)) + 0.5 * float(bb_err) + perim_w * float(sx + sy)
    return score, float(ox), float(oy), d2


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is None:
        return False
    cube_xyz, cube_yaw = cube_res
    cube_xyz = np.asarray(cube_xyz, dtype=float)
    ctx['cube_xyz'] = cube_xyz
    ctx['cube_yaw'] = float(cube_yaw)

    pts = robot.color_points('red')
    if pts is None or len(pts) < 10:
        return False
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3:
        return False

    z_top = float(np.percentile(pts[:, 2], 95))
    top_pts = pts[pts[:, 2] >= z_top - 0.010]
    if len(top_pts) >= 20:
        xy_raw = top_pts[:, :2]
    else:
        xy_raw = pts[:, :2]

    cell = 0.005
    keys = np.round(xy_raw / cell).astype(int)
    uniq, idx = np.unique(keys, axis=0, return_index=True)
    if len(idx) >= 20:
        xy = xy_raw[idx]
    else:
        xy = xy_raw

    best_score = float('inf')
    best_theta = 0.0
    best_ox = 0.0
    best_oy = 0.0
    best_d2 = None

    coarse_angles = np.linspace(-math.pi, math.pi, 181)
    for theta in coarse_angles:
        score, ox, oy, d2 = fit_tool_score(xy, float(theta), 1.0, 99.0, 0.0)
        if score < best_score:
            best_score = score
            best_theta = float(theta)
            best_ox = ox
            best_oy = oy
            best_d2 = d2

    inliers = xy[best_d2 < 0.008 ** 2]
    if len(inliers) >= 20:
        xy_fine = inliers
    else:
        xy_fine = xy

    fine_score = float('inf')
    fine_theta = best_theta
    fine_ox = best_ox
    fine_oy = best_oy
    fine_angles = best_theta + np.linspace(-math.radians(5.0), math.radians(5.0), 101)
    for theta in fine_angles:
        score, ox, oy, d2 = fit_tool_score(xy_fine, float(theta), 0.5, 99.5, 0.001)
        if score < fine_score:
            fine_score = score
            fine_theta = float(theta)
            fine_ox = ox
            fine_oy = oy

    fine_theta = wrap_angle(fine_theta)
    cw = math.cos(fine_theta)
    sw = math.sin(fine_theta)
    wx = cw * fine_ox - sw * fine_oy
    wy = sw * fine_ox + cw * fine_oy

    ctx['tool_xyz'] = np.array([wx, wy, 0.025], dtype=float)
    ctx['tool_yaw'] = float(fine_theta)
    return True


def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tool_yaw = ctx['tool_yaw']
    grasp_lx = 0.032
    grasp_z = 0.025
    hover_z = 0.14
    lift_z = 0.095

    grasp_pos = tool_to_world(tool_xyz, tool_yaw, grasp_lx, 0.0, grasp_z)
    hover_pos = np.array([grasp_pos[0], grasp_pos[1], hover_z], dtype=float)
    lift_pos = np.array([grasp_pos[0], grasp_pos[1], lift_z], dtype=float)

    robot.open()
    if not robot.move(hover_pos, tool_yaw):
        return False
    if not robot.move(grasp_pos, tool_yaw):
        return False
    robot.close()
    if not robot.move(lift_pos, tool_yaw):
        return False

    ctx['grasp_lx'] = grasp_lx
    ctx['grasp_ly'] = 0.0
    ctx['grasp_yaw'] = tool_yaw
    return True


def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    grasp_lx = ctx['grasp_lx']
    base_xy = np.array([-0.615, 0.0], dtype=float)
    cube_xy = cube_xyz[:2].astype(float)
    diff = cube_xy - base_xy
    dist = float(np.linalg.norm(diff))
    if dist < 1e-6:
        return False
    u = diff / dist
    angle_to_cube = math.atan2(u[1], u[0])

    hook_z = 0.030
    hover_z = 0.095
    hook_face_lx = 0.15
    hook_ly = 0.0625

    candidates = [
        (0.042, 0.0),
        (0.035, 0.0),
        (0.030, 0.0),
        (0.035, -math.radians(12.0)),
        (0.032, -math.radians(18.0)),
        (0.030, -math.radians(22.0)),
    ]

    dx = hook_face_lx - grasp_lx
    dy = hook_ly

    for gap, yaw_off in candidates:
        adj_gap = gap + 0.022 * math.tan(abs(yaw_off))
        hyaw = wrap_angle(angle_to_cube + yaw_off)
        target_face = cube_xy + adj_gap * u
        c = math.cos(hyaw)
        s = math.sin(hyaw)
        tcp_xy = target_face - np.array([c * dx - s * dy, s * dx + c * dy], dtype=float)
        hover_pose = np.array([tcp_xy[0], tcp_xy[1], hover_z], dtype=float)
        hook_pose = np.array([tcp_xy[0], tcp_xy[1], hook_z], dtype=float)
        if not robot.move(hover_pose, hyaw):
            continue
        if robot.move(hook_pose, hyaw):
            ctx['hook_yaw'] = hyaw
            ctx['hook_tcp'] = hook_pose
            ctx['pull_dir'] = -u
            ctx['hook_gap'] = adj_gap
            return True
    return False


def pull(robot, ctx):
    hook_tcp = ctx['hook_tcp'].copy()
    hook_yaw = ctx['hook_yaw']
    pull_dir = ctx['pull_dir']
    cube_xyz = ctx['cube_xyz']
    base_xy = np.array([-0.615, 0.0], dtype=float)

    cube_dist = float(np.linalg.norm(cube_xyz[:2] - base_xy))
    target_cube_dist = 0.45
    hook_gap = float(ctx.get('hook_gap', 0.04))
    desired_pull = max(0.25, cube_dist - target_cube_dist + hook_gap)
    tcp_dist = float(np.linalg.norm(hook_tcp[:2] - base_xy))
    max_pull = max(0.0, tcp_dist - 0.30)
    total_pull = min(desired_pull, max_pull)
    if total_pull < 0.05:
        return False

    num_steps = max(4, int(math.ceil(total_pull / 0.05)))
    moved_any = False
    for step in range(1, num_steps + 1):
        frac = float(step) / float(num_steps)
        d = frac * total_pull
        pos = np.array([
            hook_tcp[0] + d * pull_dir[0],
            hook_tcp[1] + d * pull_dir[1],
            hook_tcp[2],
        ], dtype=float)
        if not robot.move(pos, hook_yaw):
            break
        moved_any = True

    return moved_any