def score_tool_pose(obs, cad_pts, tx, ty, yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    dx = obs[:, 0] - tx
    dy = obs[:, 1] - ty
    lx = dx * c + dy * s
    ly = -dx * s + dy * c

    hx = np.maximum(np.abs(lx - 0.1) - 0.1, 0.0)
    hy = np.maximum(np.abs(ly) - 0.025, 0.0)
    d1 = hx * hx + hy * hy

    kx = np.maximum(np.abs(lx - 0.175) - 0.025, 0.0)
    ky = np.maximum(np.abs(ly - 0.05) - 0.05, 0.0)
    d2 = kx * kx + ky * ky

    d_out = np.sqrt(np.minimum(d1, d2))
    out_err = float(np.mean(np.minimum(d_out, 0.06)))

    cx = tx + cad_pts[:, 0] * c - cad_pts[:, 1] * s
    cy = ty + cad_pts[:, 0] * s + cad_pts[:, 1] * c
    ddx = cx[:, None] - obs[None, :, 0]
    ddy = cy[:, None] - obs[None, :, 1]
    d_cad = np.sqrt(np.min(ddx * ddx + ddy * ddy, axis=1))
    cad_err = float(np.mean(np.minimum(d_cad, 0.06)))

    return out_err + cad_err


def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz = np.asarray(cube_res[0], dtype=float)
    else:
        cube_xyz = None

    pts = np.asarray(robot.color_points('red'), dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or len(pts) == 0:
        tool_res = robot.find_color('red')
        if tool_res is not None:
            ctx['tool_xyz'] = np.asarray(tool_res[0], dtype=float)
            ctx['tool_yaw'] = float(tool_res[1])
        ctx['cube_xyz'] = cube_xyz
        return

    z_max = float(np.percentile(pts[:, 2], 98))
    top_pts = pts[pts[:, 2] >= (z_max - 0.008)]
    if len(top_pts) < 40:
        top_pts = pts[pts[:, 2] >= (z_max - 0.015)]
    if len(top_pts) < 20:
        top_pts = pts

    tool_z = float(np.median(top_pts[:, 2]) - 0.025)
    top_xy = top_pts[:, :2]

    if len(top_xy) > 250:
        idx = np.linspace(0, len(top_xy) - 1, 250, dtype=int)
        obs_coarse = top_xy[idx]
    else:
        obs_coarse = top_xy

    if len(top_xy) > 400:
        idx2 = np.linspace(0, len(top_xy) - 1, 400, dtype=int)
        obs_fine = top_xy[idx2]
    else:
        obs_fine = top_xy

    handle_x = np.linspace(0.01, 0.19, 10)
    handle_y = np.array([-0.016, 0.0, 0.016])
    hook_x = np.linspace(0.158, 0.192, 3)
    hook_y = np.linspace(0.035, 0.090, 4)

    cad_list = []
    for px in handle_x:
        for py in handle_y:
            cad_list.append([px, py])
    for px in hook_x:
        for py in hook_y:
            cad_list.append([px, py])
    cad_pts = np.asarray(cad_list, dtype=float)

    cad_cx = 0.00165625 / 0.01375
    cad_cy = 0.000234375 / 0.01375
    obs_mean = np.mean(obs_coarse, axis=0)

    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    scores = []
    for ang in angles:
        c = math.cos(float(ang))
        s = math.sin(float(ang))
        tx = float(obs_mean[0] - (cad_cx * c - cad_cy * s))
        ty = float(obs_mean[1] - (cad_cx * s + cad_cy * c))
        sc = score_tool_pose(obs_coarse, cad_pts, tx, ty, float(ang))
        scores.append((sc, float(ang), tx, ty))

    scores.sort(key=lambda item: item[0])
    seeds = []
    for sc, ang, tx, ty in scores:
        is_distinct = True
        for prev in seeds:
            diff = abs(math.atan2(math.sin(ang - prev[0]), math.cos(ang - prev[0])))
            if diff < math.radians(10.0):
                is_distinct = False
                break
        if is_distinct:
            seeds.append((ang, tx, ty))
        if len(seeds) >= 3:
            break

    best_score = float('inf')
    best_pose = (seeds[0][1], seeds[0][2], seeds[0][0])

    for init_yaw, init_tx, init_ty in seeds:
        cur_yaw = init_yaw
        cur_tx = init_tx
        cur_ty = init_ty
        cur_score = score_tool_pose(obs_fine, cad_pts, cur_tx, cur_ty, cur_yaw)

        step_yaw = math.radians(2.0)
        step_xy = 0.008
        for level in range(6):
            improved = True
            iters = 0
            while improved and iters < 20:
                improved = False
                iters += 1
                for delta in (-step_yaw, step_yaw):
                    cand_yaw = cur_yaw + delta
                    cand_sc = score_tool_pose(obs_fine, cad_pts, cur_tx, cur_ty, cand_yaw)
                    if cand_sc < cur_score - 1e-7:
                        cur_score = cand_sc
                        cur_yaw = cand_yaw
                        improved = True
                for delta in (-step_xy, step_xy):
                    cand_tx = cur_tx + delta
                    cand_sc = score_tool_pose(obs_fine, cad_pts, cand_tx, cur_ty, cur_yaw)
                    if cand_sc < cur_score - 1e-7:
                        cur_score = cand_sc
                        cur_tx = cand_tx
                        improved = True
                for delta in (-step_xy, step_xy):
                    cand_ty = cur_ty + delta
                    cand_sc = score_tool_pose(obs_fine, cad_pts, cur_tx, cand_ty, cur_yaw)
                    if cand_sc < cur_score - 1e-7:
                        cur_score = cand_sc
                        cur_ty = cand_ty
                        improved = True
            step_yaw *= 0.5
            step_xy *= 0.5

        if cur_score < best_score:
            best_score = cur_score
            best_pose = (cur_tx, cur_ty, cur_yaw)

    best_tx, best_ty, best_yaw = best_pose
    best_yaw = math.atan2(math.sin(best_yaw), math.cos(best_yaw))

    ctx['tool_xyz'] = np.array([best_tx, best_ty, tool_z], dtype=float)
    ctx['tool_yaw'] = float(best_yaw)
    ctx['cube_xyz'] = cube_xyz


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    tool_yaw = float(ctx['tool_yaw'])

    grasp_lx = 0.025
    grasp_ly = 0.0
    u = np.array([math.cos(tool_yaw), math.sin(tool_yaw)])
    v = np.array([-math.sin(tool_yaw), math.cos(tool_yaw)])

    grasp_xy = tool_xyz[:2] + grasp_lx * u + grasp_ly * v
    grasp_z = float(tool_xyz[2])
    z_hover = 0.13

    ctx['grasp_lx'] = grasp_lx
    ctx['grasp_ly'] = grasp_ly
    ctx['grasp_z'] = grasp_z
    ctx['z_hover'] = z_hover

    robot.open()
    moved = robot.move([float(grasp_xy[0]), float(grasp_xy[1]), z_hover], tool_yaw)
    if not moved:
        z_hover = 0.11
        ctx['z_hover'] = z_hover
        robot.move([float(grasp_xy[0]), float(grasp_xy[1]), z_hover], tool_yaw)

    moved = robot.move([float(grasp_xy[0]), float(grasp_xy[1]), grasp_z], tool_yaw)
    if not moved:
        robot.move([float(grasp_xy[0]), float(grasp_xy[1]), grasp_z + 0.005], tool_yaw)

    robot.close()
    robot.move([float(grasp_xy[0]), float(grasp_xy[1]), z_hover], tool_yaw)


def hook(robot, ctx):
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    grasp_lx = float(ctx.get('grasp_lx', 0.025))
    grasp_ly = float(ctx.get('grasp_ly', 0.0))
    grasp_z = float(ctx.get('grasp_z', 0.025))
    z_hover = float(ctx.get('z_hover', 0.13))

    base_xy = np.array([-0.615, 0.0])
    vec = cube_xyz[:2] - base_xy
    dist = float(np.linalg.norm(vec))
    u = vec / dist
    v = np.array([-u[1], u[0]])
    hold_yaw = math.atan2(float(u[1]), float(u[0]))

    hook_lx = 0.15
    hook_ly = 0.060
    rel_x = hook_lx - grasp_lx
    rel_y = hook_ly - grasp_ly

    for clearance in (0.045, 0.038, 0.032, 0.026):
        target_hook_xy = cube_xyz[:2] + clearance * u
        tcp_xy = target_hook_xy - rel_x * u - rel_y * v
        ok = robot.move([float(tcp_xy[0]), float(tcp_xy[1]), z_hover], hold_yaw)
        if not ok:
            continue
        for z_down in (grasp_z + 0.005, grasp_z + 0.010, grasp_z + 0.015):
            ok_down = robot.move([float(tcp_xy[0]), float(tcp_xy[1]), float(z_down)], hold_yaw)
            if ok_down:
                ctx['hold_yaw'] = hold_yaw
                ctx['pull_u'] = u
                ctx['pull_v'] = v
                ctx['hook_tcp_xy'] = tcp_xy
                ctx['z_down'] = float(z_down)
                ctx['hook_clearance'] = clearance
                return


def pull_once(robot, ctx):
    base_xy = np.array([-0.615, 0.0])
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    u = np.asarray(ctx['pull_u'], dtype=float)
    hold_yaw = float(ctx['hold_yaw'])
    tcp_start = np.asarray(ctx['hook_tcp_xy'], dtype=float)
    z_down = float(ctx['z_down'])
    z_hover = float(ctx.get('z_hover', 0.13))
    clearance = float(ctx.get('hook_clearance', 0.045))

    cube_dist = float(np.linalg.norm(cube_xyz[:2] - base_xy))
    target_dist = 0.42
    cube_move = max(0.0, cube_dist - target_dist)
    pull_dist = cube_move + clearance

    n_steps = max(4, int(math.ceil(pull_dist / 0.035)))
    last_xy = tcp_start.copy()
    for i in range(1, n_steps + 1):
        frac = float(i) / float(n_steps)
        target_xy = tcp_start - (frac * pull_dist) * u
        ok = robot.move([float(target_xy[0]), float(target_xy[1]), z_down], hold_yaw)
        if ok:
            last_xy = target_xy
        else:
            break

    robot.move([float(last_xy[0]), float(last_xy[1]), z_hover], hold_yaw)
    return cube_dist


def pull(robot, ctx):
    base_xy = np.array([-0.615, 0.0])
    prev_dist = pull_once(robot, ctx)

    check = robot.find_color('blue')
    if check is not None:
        new_cube = np.asarray(check[0], dtype=float)
        new_dist = float(np.linalg.norm(new_cube[:2] - base_xy))
        if new_dist >= 0.56 and new_dist < prev_dist + 0.1:
            ctx['cube_xyz'] = new_cube
            hook(robot, ctx)
            pull_once(robot, ctx)