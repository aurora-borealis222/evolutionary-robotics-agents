def perceive(robot, ctx):
    raw = robot.color_points('red')
    if raw is None:
        raise RuntimeError('No red point cloud returned')
    pts = np.asarray(raw, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3 or pts.shape[0] < 10:
        raise RuntimeError('Insufficient red points for tool perception')

    pts = pts[np.all(np.isfinite(pts[:, :3]), axis=1), :3]
    if pts.shape[0] < 10:
        raise RuntimeError('Insufficient finite red points')

    z_med = float(np.median(pts[:, 2]))
    pts = pts[np.abs(pts[:, 2] - z_med) < 0.08]
    xy_med = np.median(pts[:, :2], axis=0)
    dist_med = np.linalg.norm(pts[:, :2] - xy_med, axis=1)
    pts = pts[dist_med < 0.30]
    if pts.shape[0] < 10:
        raise RuntimeError('Insufficient filtered red points')

    z_hi = float(np.percentile(pts[:, 2], 95))
    top_mask = (pts[:, 2] >= z_hi - 0.015) & (pts[:, 2] <= z_hi + 0.015)
    use_pts = pts[top_mask] if np.sum(top_mask) >= 30 else pts
    tool_z = 0.025 if abs(z_hi - 0.05) < 0.02 else float(z_hi - 0.025)

    xy = use_pts[:, :2]
    cell = 0.006
    xy_min = xy.min(axis=0)
    keys = np.floor((xy - xy_min) / cell).astype(np.int64)
    codes = keys[:, 0] * 1000000 + keys[:, 1]
    unique_codes, unique_idx = np.unique(codes, return_index=True)
    if unique_codes.shape[0] < 10:
        xy_ds = xy
    else:
        xy_ds = xy[unique_idx]
    if xy_ds.shape[0] > 600:
        step = int(math.ceil(xy_ds.shape[0] / 600.0))
        xy_ds = xy_ds[::step]

    hx = np.linspace(0.0, 0.20, 21)
    hy = np.linspace(-0.025, 0.025, 6)
    hxg, hyg = np.meshgrid(hx, hy)
    handle_pts = np.column_stack([hxg.ravel(), hyg.ravel()])

    kx = np.linspace(0.15, 0.20, 6)
    ky = np.linspace(0.035, 0.10, 7)
    kxg, kyg = np.meshgrid(kx, ky)
    hook_pts = np.column_stack([kxg.ravel(), kyg.ravel()])
    model_pts = np.vstack([handle_pts, hook_pts])

    def data_to_model_d2(lx, ly):
        dx_h = np.maximum(0.0, np.maximum(-lx, lx - 0.20))
        dy_h = np.maximum(0.0, np.maximum(-0.025 - ly, ly - 0.025))
        d2_h = dx_h * dx_h + dy_h * dy_h
        dx_k = np.maximum(0.0, np.maximum(0.15 - lx, lx - 0.20))
        dy_k = np.maximum(0.0, np.maximum(-ly, ly - 0.10))
        d2_k = dx_k * dx_k + dy_k * dy_k
        return np.minimum(d2_h, d2_k)

    def sym_loss(ox, oy, yaw):
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        dx = xy_ds[:, 0] - ox
        dy = xy_ds[:, 1] - oy
        lx = dx * cy + dy * sy
        ly = -dx * sy + dy * cy
        d2_d2m = data_to_model_d2(lx, ly)
        diff_x = model_pts[:, 0:1] - lx[None, :]
        diff_y = model_pts[:, 1:2] - ly[None, :]
        d2_m2d = np.min(diff_x * diff_x + diff_y * diff_y, axis=1)
        cap = 0.02 * 0.02
        return float(np.mean(np.minimum(d2_d2m, cap)) + np.mean(np.minimum(d2_m2d, cap)))

    center = np.mean(xy_ds, axis=0)
    xy_c = xy_ds - center
    n_sectors = 12
    sector_best = [None] * n_sectors
    angles = np.linspace(-math.pi, math.pi, 180, endpoint=False)
    for ang in angles:
        ca = math.cos(ang)
        sa = math.sin(ang)
        u = xy_c[:, 0] * ca + xy_c[:, 1] * sa
        v = -xy_c[:, 0] * sa + xy_c[:, 1] * ca
        u_lo, u_hi = np.percentile(u, [1.0, 99.0])
        v_lo, v_hi = np.percentile(v, [1.0, 99.0])
        ou = 0.5 * (u_lo + u_hi) - 0.10
        ov = 0.5 * (v_lo + v_hi) - 0.0375
        lx = u - ou
        ly = v - ov
        d2 = data_to_model_d2(lx, ly)
        span_err = ((u_hi - u_lo) - 0.20) ** 2 + ((v_hi - v_lo) - 0.125) ** 2
        score = float(np.mean(np.minimum(d2, 0.02 * 0.02))) + 0.2 * float(span_err)
        ox = float(center[0] + ou * ca - ov * sa)
        oy = float(center[1] + ou * sa + ov * ca)
        sec = int(((ang + math.pi) / (2.0 * math.pi)) * n_sectors) % n_sectors
        if sector_best[sec] is None or score < sector_best[sec][0]:
            sector_best[sec] = (score, ox, oy, float(ang))

    best_loss = None
    best_ox = float(center[0])
    best_oy = float(center[1])
    best_yaw = 0.0
    for cand in sector_best:
        if cand is None:
            continue
        loss = sym_loss(cand[1], cand[2], cand[3])
        if best_loss is None or loss < best_loss:
            best_loss = loss
            best_ox = cand[1]
            best_oy = cand[2]
            best_yaw = cand[3]

    levels = [
        (math.radians(1.0), 4, 0.004, 3),
        (math.radians(0.25), 4, 0.0015, 3),
        (math.radians(0.1), 4, 0.0005, 3),
    ]
    for y_step, y_n, xy_step, xy_n in levels:
        for pass_idx in range(2):
            cb = math.cos(best_yaw)
            sb = math.sin(best_yaw)
            mid_x = best_ox + 0.10 * cb - 0.0375 * sb
            mid_y = best_oy + 0.10 * sb + 0.0375 * cb
            cur_yaw = best_yaw
            for iy in range(-y_n, y_n + 1):
                if iy == 0:
                    continue
                cand_yaw = cur_yaw + iy * y_step
                cy = math.cos(cand_yaw)
                sy = math.sin(cand_yaw)
                cand_ox = mid_x - (0.10 * cy - 0.0375 * sy)
                cand_oy = mid_y - (0.10 * sy + 0.0375 * cy)
                loss = sym_loss(cand_ox, cand_oy, cand_yaw)
                if loss < best_loss:
                    best_loss = loss
                    best_ox = cand_ox
                    best_oy = cand_oy
                    best_yaw = cand_yaw

            cb = math.cos(best_yaw)
            sb = math.sin(best_yaw)
            cur_ox, cur_oy = best_ox, best_oy
            for ix in range(-xy_n, xy_n + 1):
                if ix == 0:
                    continue
                shift = ix * xy_step
                cand_ox = cur_ox + shift * cb
                cand_oy = cur_oy + shift * sb
                loss = sym_loss(cand_ox, cand_oy, best_yaw)
                if loss < best_loss:
                    best_loss = loss
                    best_ox = cand_ox
                    best_oy = cand_oy

            cur_ox, cur_oy = best_ox, best_oy
            for iv in range(-xy_n, xy_n + 1):
                if iv == 0:
                    continue
                shift = iv * xy_step
                cand_ox = cur_ox - shift * sb
                cand_oy = cur_oy + shift * cb
                loss = sym_loss(cand_ox, cand_oy, best_yaw)
                if loss < best_loss:
                    best_loss = loss
                    best_ox = cand_ox
                    best_oy = cand_oy

    best_yaw = math.atan2(math.sin(best_yaw), math.cos(best_yaw))
    cube_res = robot.find_color('blue')
    if cube_res is None:
        raise RuntimeError('Blue cube not found')
    cube_xyz = np.asarray(cube_res[0], dtype=float)

    ctx['tool_xyz'] = np.array([best_ox, best_oy, tool_z], dtype=float)
    ctx['tool_yaw'] = float(best_yaw)
    ctx['cube_xyz'] = cube_xyz


def grasp_tool(robot, ctx):
    tool_xyz = np.asarray(ctx['tool_xyz'], dtype=float)
    tool_yaw = float(ctx['tool_yaw'])
    grasp_z = float(tool_xyz[2])
    travel_z = 0.15
    grasp_ly = 0.0

    robot.open()
    ct = math.cos(tool_yaw)
    st = math.sin(tool_yaw)

    grasped = False
    chosen_lx = 0.045
    chosen_off = 0.0
    chosen_xy = None
    chosen_tcp_yaw = tool_yaw

    for cand_lx in (0.045, 0.055, 0.065):
        gx = float(tool_xyz[0] + cand_lx * ct - grasp_ly * st)
        gy = float(tool_xyz[1] + cand_lx * st + grasp_ly * ct)
        for yaw_off in (0.0, math.pi):
            tcp_yaw = math.atan2(math.sin(tool_yaw + yaw_off), math.cos(tool_yaw + yaw_off))
            if not robot.move([gx, gy, travel_z], tcp_yaw):
                continue
            if robot.move([gx, gy, grasp_z], tcp_yaw):
                grasped = True
                chosen_lx = cand_lx
                chosen_off = yaw_off
                chosen_xy = (gx, gy)
                chosen_tcp_yaw = tcp_yaw
                break
        if grasped:
            break

    if not grasped:
        raise RuntimeError('Failed to reach tool grasp pose')

    robot.close()
    if not robot.move([chosen_xy[0], chosen_xy[1], travel_z], chosen_tcp_yaw):
        robot.move([chosen_xy[0], chosen_xy[1], 0.12], chosen_tcp_yaw)

    ctx['grasp_lx'] = float(chosen_lx)
    ctx['grasp_ly'] = float(grasp_ly)
    ctx['tcp_yaw_offset'] = float(chosen_off)
    ctx['tool_grasp_z'] = float(grasp_z)
    ctx['travel_z'] = float(travel_z)
    ctx['grasp_tcp_xyz'] = np.array([chosen_xy[0], chosen_xy[1], travel_z], dtype=float)


def hook(robot, ctx):
    cube_xyz = np.asarray(ctx['cube_xyz'], dtype=float)
    grasp_lx = float(ctx.get('grasp_lx', 0.045))
    grasp_ly = float(ctx.get('grasp_ly', 0.0))
    tcp_yaw_offset = float(ctx.get('tcp_yaw_offset', 0.0))
    travel_z = float(ctx.get('travel_z', 0.15))

    base_x = -0.615
    base_y = 0.0
    vx = float(cube_xyz[0] - base_x)
    vy = float(cube_xyz[1] - base_y)
    dist = math.hypot(vx, vy)
    if dist < 1e-6:
        raise RuntimeError('Invalid cube position relative to base')
    alpha = math.atan2(vy, vx)
    pull_dir = np.array([-vx / dist, -vy / dist], dtype=float)

    target_ly = 0.0625
    candidates = [
        (-15.0, 0.110),
        (-20.0, 0.110),
        (-20.0, 0.118),
        (-25.0, 0.120),
        (-10.0, 0.110),
        (0.0, 0.110),
        (0.0, 0.120),
        (-25.0, 0.125),
    ]

    hooked = False
    hook_tcp_xyz = None
    hook_tcp_yaw = 0.0
    hook_tool_yaw = 0.0
    hook_z = 0.028

    for delta_deg, target_lx in candidates:
        desired_tool_yaw = alpha + math.radians(delta_deg)
        tcp_yaw = math.atan2(
            math.sin(desired_tool_yaw + tcp_yaw_offset),
            math.cos(desired_tool_yaw + tcp_yaw_offset),
        )
        ct = math.cos(desired_tool_yaw)
        st = math.sin(desired_tool_yaw)
        dlx = grasp_lx - target_lx
        dly = grasp_ly - target_ly
        tx = float(cube_xyz[0] + dlx * ct - dly * st)
        ty = float(cube_xyz[1] + dlx * st + dly * ct)

        if not robot.move([tx, ty, travel_z], tcp_yaw):
            continue
        for hz in (0.028, 0.032, 0.036):
            if robot.move([tx, ty, hz], tcp_yaw):
                hooked = True
                hook_tcp_xyz = np.array([tx, ty, hz], dtype=float)
                hook_tcp_yaw = tcp_yaw
                hook_tool_yaw = desired_tool_yaw
                hook_z = hz
                break
        if hooked:
            break

    if not hooked:
        raise RuntimeError('Failed to move tool to hook pose behind cube')

    ctx['hook_tcp_xyz'] = hook_tcp_xyz
    ctx['hook_tcp_yaw'] = float(hook_tcp_yaw)
    ctx['hook_tool_yaw'] = float(hook_tool_yaw)
    ctx['hook_z'] = float(hook_z)
    ctx['pull_dir'] = pull_dir
    ctx['hook_alpha'] = float(alpha)


def pull(robot, ctx):
    base_xy = np.array([-0.615, 0.0], dtype=float)
    travel_z = float(ctx.get('travel_z', 0.15))
    grasp_lx = float(ctx.get('grasp_lx', 0.045))
    grasp_ly = float(ctx.get('grasp_ly', 0.0))
    tcp_yaw_offset = float(ctx.get('tcp_yaw_offset', 0.0))

    def do_pull_pass(start_tcp_xyz, tcp_yaw, hook_z, pull_dir, cube_xyz):
        cube_dist = float(np.linalg.norm(cube_xyz[:2] - base_xy))
        target_cube_dist = 0.44
        desired_pull = max(0.20, (cube_dist - target_cube_dist) + 0.04)

        cur_xy = start_tcp_xyz[:2].copy()
        cur_dist_tcp = float(np.linalg.norm(cur_xy - base_xy))
        max_pull = max(0.05, cur_dist_tcp - 0.30)
        pull_dist = min(desired_pull, max_pull)

        step_size = 0.04
        pulled = 0.0
        while pulled < pull_dist - 1e-4:
            ds = min(step_size, pull_dist - pulled)
            next_xy = cur_xy + ds * pull_dir
            if robot.move([float(next_xy[0]), float(next_xy[1]), hook_z], tcp_yaw):
                cur_xy = next_xy
                pulled += ds
            else:
                half_ds = 0.5 * ds
                next_xy = cur_xy + half_ds * pull_dir
                if half_ds >= 0.01 and robot.move([float(next_xy[0]), float(next_xy[1]), hook_z], tcp_yaw):
                    cur_xy = next_xy
                    pulled += half_ds
                else:
                    break

        robot.move([float(cur_xy[0]), float(cur_xy[1]), travel_z], tcp_yaw)
        return np.array([cur_xy[0], cur_xy[1], travel_z], dtype=float)

    final_tcp = do_pull_pass(
        np.asarray(ctx['hook_tcp_xyz'], dtype=float),
        float(ctx['hook_tcp_yaw']),
        float(ctx['hook_z']),
        np.asarray(ctx['pull_dir'], dtype=float),
        np.asarray(ctx['cube_xyz'], dtype=float),
    )

    cube_res = robot.find_color('blue')
    if cube_res is not None:
        new_cube = np.asarray(cube_res[0], dtype=float)
        new_dist = float(np.linalg.norm(new_cube[:2] - base_xy))
        if new_dist >= 0.54:
            vx = float(new_cube[0] - base_xy[0])
            vy = float(new_cube[1] - base_xy[1])
            alpha = math.atan2(vy, vx)
            pdir = np.array([-vx / new_dist, -vy / new_dist], dtype=float)
            target_ly = 0.0625
            for delta_deg, target_lx in ((-15.0, 0.110), (-20.0, 0.118), (0.0, 0.110)):
                desired_tool_yaw = alpha + math.radians(delta_deg)
                tcp_yaw = math.atan2(
                    math.sin(desired_tool_yaw + tcp_yaw_offset),
                    math.cos(desired_tool_yaw + tcp_yaw_offset),
                )
                ct = math.cos(desired_tool_yaw)
                st = math.sin(desired_tool_yaw)
                dlx = grasp_lx - target_lx
                dly = grasp_ly - target_ly
                tx = float(new_cube[0] + dlx * ct - dly * st)
                ty = float(new_cube[1] + dlx * st + dly * ct)
                if not robot.move([tx, ty, travel_z], tcp_yaw):
                    continue
                if robot.move([tx, ty, 0.028], tcp_yaw):
                    final_tcp = do_pull_pass(
                        np.array([tx, ty, 0.028], dtype=float),
                        tcp_yaw,
                        0.028,
                        pdir,
                        new_cube,
                    )
                    break

    ctx['final_tcp_xyz'] = final_tcp