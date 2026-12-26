def perceive(robot, ctx):
    cube_res = robot.find_color('blue')
    if cube_res is not None:
        cube_xyz, cube_yaw = cube_res
        ctx['cube_xyz'] = np.array(cube_xyz, dtype=float)
        ctx['cube_yaw'] = float(cube_yaw)
    else:
        ctx['cube_xyz'] = None
        ctx['cube_yaw'] = 0.0
    pts = robot.color_points('red')
    if pts is None or len(pts) == 0:
        ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
        ctx['tool_yaw'] = 0.0
        return
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[1] < 3:
        ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
        ctx['tool_yaw'] = 0.0
        return
    finite_mask = np.isfinite(pts[:, :3]).all(axis=1)
    pts = pts[finite_mask, :3]
    if len(pts) == 0:
        ctx['tool_xyz'] = np.array([0.0, 0.0, 0.025], dtype=float)
        ctx['tool_yaw'] = 0.0
        return
    if len(pts) >= 30:
        x_lo, x_hi = (float(np.percentile(pts[:, 0], 1)), float(np.percentile(pts[:, 0], 99)))
        y_lo, y_hi = (float(np.percentile(pts[:, 1], 1)), float(np.percentile(pts[:, 1], 99)))
        if x_hi - x_lo > 0.3 or y_hi - y_lo > 0.25:
            if x_hi <= x_lo:
                x_hi = x_lo + 0.001
            if y_hi <= y_lo:
                y_hi = y_lo + 0.001
            nx = max(1, min(60, int(math.ceil((x_hi - x_lo) / 0.05))))
            ny = max(1, min(60, int(math.ceil((y_hi - y_lo) / 0.05))))
            hist, x_edges, y_edges = np.histogram2d(pts[:, 0], pts[:, 1], bins=[nx, ny], range=[[x_lo, x_hi], [y_lo, y_hi]])
            flat_idx = int(np.argmax(hist))
            ix = flat_idx // ny
            iy = flat_idx % ny
            cx0 = 0.5 * (x_edges[ix] + x_edges[ix + 1])
            cy0 = 0.5 * (y_edges[iy] + y_edges[iy + 1])
            keep = (np.abs(pts[:, 0] - cx0) <= 0.25) & (np.abs(pts[:, 1] - cy0) <= 0.18)
            if int(np.sum(keep)) >= 20:
                pts = pts[keep]
    z_vals = pts[:, 2]
    z_lo = float(np.min(z_vals))
    z_hi = float(np.max(z_vals))
    if z_hi - z_lo > 0.004:
        n_bins = max(5, min(100, int(math.ceil((z_hi - z_lo) / 0.002))))
        counts, edges = np.histogram(z_vals, bins=n_bins)
        max_c = int(np.max(counts))
        good = np.where(counts >= max(3, int(0.25 * max_c)))[0]
        if len(good) > 0:
            top_bin = int(good[-1])
            z_est = 0.5 * (edges[top_bin] + edges[top_bin + 1])
        else:
            z_est = float(np.percentile(z_vals, 95))
        top_band = z_vals[np.abs(z_vals - z_est) <= 0.006]
        if len(top_band) >= 5:
            z_top = float(np.median(top_band))
        else:
            z_top = z_est
    else:
        z_top = float(np.median(z_vals))
    tool_z = z_top - 0.025
    top = pts[np.abs(pts[:, 2] - z_top) <= 0.008]
    if len(top) < 15:
        top = pts[pts[:, 2] >= z_top - 0.015]
    if len(top) < 10:
        top = pts
    fit_pts = pts[(pts[:, 2] >= z_top - 0.042) & (pts[:, 2] <= z_top + 0.008)]
    if len(fit_pts) < 15:
        fit_pts = top
    if len(fit_pts) > 800:
        sample_idx = np.linspace(0, len(fit_pts) - 1, 800, dtype=int)
        fit_xy = fit_pts[sample_idx, :2]
    else:
        fit_xy = fit_pts[:, :2]
    px = fit_xy[:, 0]
    py = fit_xy[:, 1]
    x_min = float(np.percentile(top[:, 0], 1.0))
    x_max = float(np.percentile(top[:, 0], 99.0))
    y_min = float(np.percentile(top[:, 1], 1.0))
    y_max = float(np.percentile(top[:, 1], 99.0))
    ty_box = 0.5 * (y_min + 0.025 + (y_max - 0.1))
    handle_pts = top[top[:, 0] < x_max - 0.07]
    if len(handle_pts) >= 10:
        hy_min = float(np.percentile(handle_pts[:, 1], 1.0))
        hy_max = float(np.percentile(handle_pts[:, 1], 99.0))
        ty_handle = 0.5 * (hy_min + hy_max)
    else:
        ty_handle = ty_box
    candidates = [(0.5 * (x_min + (x_max - 0.2)), ty_handle), (x_min, ty_handle), (x_max - 0.2, ty_handle), (0.5 * (x_min + (x_max - 0.2)), ty_box), (x_max - 0.2, y_max - 0.1), (x_min, y_min + 0.025)]
    hook_pts = top[top[:, 1] > ty_handle + 0.04]
    if len(hook_pts) >= 10:
        kx_min = float(np.percentile(hook_pts[:, 0], 1.0))
        kx_max = float(np.percentile(hook_pts[:, 0], 99.0))
        tx_hook = 0.5 * (kx_min + kx_max) - 0.175
        candidates.append((tx_hook, ty_handle))
        candidates.append((tx_hook, ty_box))
        candidates.append((kx_min - 0.15, ty_handle))
        candidates.append((kx_max - 0.2, ty_handle))

    def fit_cost(tx, ty):
        dxh = np.maximum(0.0, np.maximum(tx - px, px - (tx + 0.2)))
        dyh = np.maximum(0.0, np.maximum(ty - 0.025 - py, py - (ty + 0.025)))
        dh2 = dxh * dxh + dyh * dyh
        dxk = np.maximum(0.0, np.maximum(tx + 0.15 - px, px - (tx + 0.2)))
        dyk = np.maximum(0.0, np.maximum(ty - py, py - (ty + 0.1)))
        dk2 = dxk * dxk + dyk * dyk
        d = np.sqrt(np.minimum(dh2, dk2))
        return float(np.mean(np.minimum(d, 0.015)))
    best_tx, best_ty = candidates[0]
    best_cost = fit_cost(best_tx, best_ty)
    for cand_tx, cand_ty in candidates[1:]:
        cost = fit_cost(cand_tx, cand_ty)
        if cost < best_cost:
            best_cost = cost
            best_tx = cand_tx
            best_ty = cand_ty
    xs = np.linspace(best_tx - 0.03, best_tx + 0.03, 13)
    ys = np.linspace(best_ty - 0.03, best_ty + 0.03, 13)
    for cx in xs:
        for cy in ys:
            cost = fit_cost(float(cx), float(cy))
            if cost < best_cost:
                best_cost = cost
                best_tx = float(cx)
                best_ty = float(cy)
    fxs = np.linspace(best_tx - 0.008, best_tx + 0.008, 17)
    fys = np.linspace(best_ty - 0.008, best_ty + 0.008, 17)
    grid_tx = []
    grid_ty = []
    grid_cost = []
    for cx in fxs:
        for cy in fys:
            cost = fit_cost(float(cx), float(cy))
            grid_tx.append(float(cx))
            grid_ty.append(float(cy))
            grid_cost.append(cost)
    grid_cost_arr = np.asarray(grid_cost, dtype=float)
    min_cost = float(np.min(grid_cost_arr))
    near_opt = grid_cost_arr <= min_cost + 2e-05
    if np.any(near_opt):
        tool_x = float(np.mean(np.asarray(grid_tx, dtype=float)[near_opt]))
        tool_y = float(np.mean(np.asarray(grid_ty, dtype=float)[near_opt]))
    else:
        idx_min = int(np.argmin(grid_cost_arr))
        tool_x = grid_tx[idx_min]
        tool_y = grid_ty[idx_min]
    ctx['tool_xyz'] = np.array([tool_x, tool_y, tool_z], dtype=float)
    ctx['tool_yaw'] = 0.0

def grasp_tool(robot, ctx):
    tool_xyz = ctx['tool_xyz']
    tx, ty, tz = (float(tool_xyz[0]), float(tool_xyz[1]), float(tool_xyz[2]))
    grasp_dx = 0.03
    grasp_y = ty
    grasp_z = tz
    lift_z = tz + 0.1
    robot.open()
    for dx in (0.03, 0.04, 0.05):
        cand_x = tx + dx
        if robot.move([cand_x, grasp_y, lift_z], 0.0):
            if robot.move([cand_x, grasp_y, grasp_z], 0.0):
                grasp_dx = dx
                break
            robot.move([cand_x, grasp_y, lift_z], 0.0)
    robot.close()
    robot.move([tx + grasp_dx, grasp_y, lift_z], 0.0)
    ctx['grasp_dx'] = grasp_dx
    ctx['lift_z'] = lift_z
    ctx['hook_dx_inner'] = 0.15 - grasp_dx
    ctx['hook_dx_outer'] = 0.2 - grasp_dx
    ctx['hook_dy'] = 0.058
    ctx['down_z'] = tz + 0.008

def hook(robot, ctx):
    cube_xyz = ctx['cube_xyz']
    cx, cy = (float(cube_xyz[0]), float(cube_xyz[1]))
    hook_dx_inner = ctx['hook_dx_inner']
    hook_dy = ctx['hook_dy']
    lift_z = ctx['lift_z']
    down_z = ctx['down_z']
    tz = float(ctx['tool_xyz'][2])
    hook_y = cy - hook_dy
    hook_x = None
    chosen_lift_z = lift_z
    for margin in (0.025, 0.018, 0.012, 0.006, 0.002):
        cand_x = cx + 0.02 + margin - hook_dx_inner
        ok_lift = False
        for lz in (lift_z, tz + 0.08, tz + 0.065):
            if robot.move([cand_x, hook_y, lz], 0.0):
                chosen_lift_z = lz
                ok_lift = True
                break
        if ok_lift:
            if robot.move([cand_x, hook_y, down_z], 0.0):
                hook_x = cand_x
                break
            robot.move([cand_x, hook_y, chosen_lift_z], 0.0)
    if hook_x is None:
        hook_x = cx + 0.02 + 0.015 - hook_dx_inner
        robot.move([hook_x, hook_y, down_z], 0.0)
    ctx['hook_x'] = hook_x
    ctx['hook_y'] = hook_y
    ctx['lift_z'] = chosen_lift_z

def pull(robot, ctx):
    base_x = -0.615
    base_y = 0.0
    hook_dx_inner = float(ctx['hook_dx_inner'])
    curr_x = float(ctx['hook_x'])
    curr_y = float(ctx['hook_y'])
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    hook_dy = float(ctx['hook_dy'])
    tz = float(ctx['tool_xyz'][2])
    curr_z = down_z
    desired_dist = 0.48
    min_tcp_x = base_x + 0.15
    for attempt in range(3):
        cube_y = curr_y + hook_dy
        if cube_y - base_y < -0.05:
            est_cx = curr_x + hook_dx_inner - 0.02
            vx = base_x - est_cx
            vy = base_y - cube_y
            dist_now = math.hypot(vx, vy)
            if dist_now > desired_dist:
                pull_len = dist_now - desired_dist
                ux = vx / dist_now
                uy = vy / dist_now
                if ux < -0.1:
                    ratio = min(0.45, max(0.0, uy / -ux))
                    norm = math.hypot(1.0, ratio)
                    dx_total = -pull_len / norm
                    dy_total = pull_len * ratio / norm
                else:
                    dx_total = -pull_len
                    dy_total = 0.0
                target_x = curr_x + dx_total
                target_y = curr_y + dy_total
            else:
                target_x = curr_x
                target_y = curr_y
        else:
            dy_base = abs(cube_y - base_y)
            if dy_base < desired_dist:
                target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
            elif dy_base < 0.57:
                target_cx = base_x + math.sqrt(0.57 * 0.57 - dy_base * dy_base)
            else:
                target_cx = base_x + 0.15
            target_x = target_cx + 0.02 - hook_dx_inner
            target_y = curr_y
        if target_x > curr_x:
            target_x = curr_x
            target_y = curr_y
        if target_x < min_tcp_x:
            if curr_x <= min_tcp_x:
                target_x = curr_x
                target_y = curr_y
            else:
                frac = (min_tcp_x - curr_x) / (target_x - curr_x)
                target_x = min_tcp_x
                target_y = curr_y + (target_y - curr_y) * frac
        step_size = 0.03
        rem_dx = target_x - curr_x
        rem_dy = target_y - curr_y
        rem_dist = math.hypot(rem_dx, rem_dy)
        start_x = curr_x
        while rem_dist > 0.004:
            dir_x = rem_dx / rem_dist
            dir_y = rem_dy / rem_dist
            moved = False
            tried_s = []
            for s in (step_size, step_size * 0.5, 0.01):
                s_use = min(s, rem_dist)
                if s_use < 0.004:
                    continue
                if any((abs(s_use - prev_s) < 0.002 for prev_s in tried_s)):
                    continue
                tried_s.append(s_use)
                nx = curr_x + dir_x * s_use
                ny = curr_y + dir_y * s_use
                if robot.move([nx, ny, curr_z], 0.0):
                    curr_x = nx
                    curr_y = ny
                    moved = True
                    break
            if not moved and abs(dir_y) > 0.01:
                s_use = min(0.02, abs(target_x - curr_x))
                if s_use >= 0.004:
                    nx = curr_x - s_use
                    if robot.move([nx, curr_y, curr_z], 0.0):
                        curr_x = nx
                        target_y = curr_y
                        moved = True
            if not moved:
                for z_cand in (tz + 0.014, tz + 0.02, tz + 0.026):
                    if z_cand <= curr_z + 0.002:
                        continue
                    if robot.move([curr_x, curr_y, z_cand], 0.0):
                        curr_z = z_cand
                        s_use = min(step_size, rem_dist)
                        nx = curr_x + dir_x * s_use
                        ny = curr_y + dir_y * s_use
                        if robot.move([nx, ny, curr_z], 0.0):
                            curr_x = nx
                            curr_y = ny
                            moved = True
                            break
                        if s_use > 0.015:
                            nx = curr_x + dir_x * 0.012
                            ny = curr_y + dir_y * 0.012
                            if robot.move([nx, ny, curr_z], 0.0):
                                curr_x = nx
                                curr_y = ny
                                moved = True
                                break
            if not moved:
                break
            rem_dx = target_x - curr_x
            rem_dy = target_y - curr_y
            rem_dist = math.hypot(rem_dx, rem_dy)
        safe_lift_z = lift_z
        lifted = False
        for lz in (lift_z, curr_z + 0.07, curr_z + 0.055, curr_z + 0.04, tz + 0.065):
            if lz <= curr_z + 0.015:
                continue
            if robot.move([curr_x, curr_y, lz], 0.0):
                safe_lift_z = lz
                lifted = True
                break
        if lifted:
            for rx, ry in ((curr_x, curr_y - 0.1), (curr_x + 0.08, curr_y - 0.08), (curr_x + 0.1, curr_y)):
                if robot.move([rx, ry, safe_lift_z], 0.0):
                    break
        res = robot.find_color('blue')
        if res is None and lifted:
            robot.move([curr_x + 0.15, curr_y - 0.12, safe_lift_z], 0.0)
            res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = (float(new_cube_xyz[0]), float(new_cube_xyz[1]))
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.56 or attempt == 2:
            break
        if abs(curr_x - start_x) < 0.02 and attempt == 0:
            use_hook_dy = hook_dy - 0.005
        else:
            use_hook_dy = hook_dy
        new_hook_y = ncy - use_hook_dy
        rehooked = False
        for margin in (0.025, 0.018, 0.01, 0.004):
            cand_x = ncx + 0.02 + margin - hook_dx_inner
            chosen_lz = None
            for lz in (safe_lift_z, lift_z, tz + 0.08, tz + 0.065):
                if robot.move([cand_x, new_hook_y, lz], 0.0):
                    chosen_lz = lz
                    break
            if chosen_lz is not None:
                for z_down in (down_z, tz + 0.014, tz + 0.02):
                    if robot.move([cand_x, new_hook_y, z_down], 0.0):
                        curr_x = cand_x
                        curr_y = new_hook_y
                        curr_z = z_down
                        rehooked = True
                        break
                if rehooked:
                    break
                robot.move([cand_x, new_hook_y, chosen_lz], 0.0)
        if not rehooked:
            break
        desired_dist = 0.46
        hook_dy = use_hook_dy
        lift_z = safe_lift_z