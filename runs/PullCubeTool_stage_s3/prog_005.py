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
    hook_x = float(ctx['hook_x'])
    hook_y = float(ctx['hook_y'])
    down_z = float(ctx['down_z'])
    lift_z = float(ctx['lift_z'])
    hook_dy = float(ctx['hook_dy'])
    min_tcp_dist = 0.28
    desired_dist = 0.48
    chosen_lift_z = lift_z
    for attempt in range(3):
        est_cx = hook_x + hook_dx_inner - 0.02
        est_cy = hook_y + hook_dy
        dx_b = est_cx - base_x
        dy_b = est_cy - base_y
        r_b = math.hypot(dx_b, dy_b)
        if est_cy > 0.02 and r_b > desired_dist:
            scale = desired_dist / r_b
            target_cx = base_x + dx_b * scale
            target_cy = base_y + dy_b * scale
            target_x = min(hook_x, target_cx + 0.02 - hook_dx_inner)
            target_y = min(hook_y, target_cy - 0.045)
        else:
            dy_abs = abs(dy_b)
            if dy_abs < desired_dist:
                target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_abs * dy_abs)
            else:
                target_cx = base_x + 0.25
            target_x = min(hook_x, target_cx + 0.02 - hook_dx_inner)
            target_y = hook_y
        total_dist = math.hypot(target_x - hook_x, target_y - hook_y)
        curr_x = hook_x
        curr_y = hook_y
        active_z = down_z
        if total_dist > 0.002:
            steps = max(1, int(math.ceil(total_dist / 0.04)))
            for i in range(1, steps + 1):
                frac = i / float(steps)
                nx = hook_x + (target_x - hook_x) * frac
                ny = hook_y + (target_y - hook_y) * frac
                if math.hypot(nx - base_x, ny - base_y) < min_tcp_dist:
                    break
                if robot.move([nx, ny, active_z], 0.0):
                    curr_x = nx
                    curr_y = ny
                    continue
                mx = 0.5 * (curr_x + nx)
                my = 0.5 * (curr_y + ny)
                if math.hypot(mx - base_x, my - base_y) >= min_tcp_dist and robot.move([mx, my, active_z], 0.0):
                    curr_x = mx
                    curr_y = my
                    if robot.move([nx, ny, active_z], 0.0):
                        curr_x = nx
                        curr_y = ny
                        continue
                if i == 1 and curr_x == hook_x and (curr_y == hook_y):
                    alt_z = down_z + 0.006
                    alt_x = curr_x - min(0.025, curr_x - target_x)
                    if math.hypot(alt_x - base_x, curr_y - base_y) >= min_tcp_dist and robot.move([alt_x, curr_y, alt_z], 0.0):
                        curr_x = alt_x
                        active_z = alt_z
                        continue
                break
        pulled_dist = math.hypot(curr_x - hook_x, curr_y - hook_y)
        lifted = False
        for lz in (chosen_lift_z, down_z + 0.06, down_z + 0.04):
            if robot.move([curr_x, curr_y, lz], 0.0):
                chosen_lift_z = lz
                lifted = True
                break
        if not lifted:
            chosen_lift_z = lift_z
        if curr_y > -0.1:
            clear_cands = [(curr_x, curr_y - 0.1), (curr_x + 0.08, curr_y)]
        else:
            clear_cands = [(curr_x + 0.08, curr_y), (curr_x, curr_y + 0.12)]
        cleared = False
        for cx_clr, cy_clr in clear_cands:
            if math.hypot(cx_clr - base_x, cy_clr - base_y) >= min_tcp_dist and robot.move([cx_clr, cy_clr, chosen_lift_z], 0.0):
                cleared = True
                break
        res = robot.find_color('blue')
        if res is None and (not cleared):
            for cx_clr, cy_clr in ((curr_x + 0.08, curr_y - 0.08), (curr_x + 0.1, curr_y)):
                if robot.move([cx_clr, cy_clr, chosen_lift_z], 0.0):
                    break
            res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = (float(new_cube_xyz[0]), float(new_cube_xyz[1]))
        ctx['cube_xyz'] = np.array(new_cube_xyz, dtype=float)
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.56 or attempt == 2:
            break
        if attempt >= 1 and pulled_dist < 0.005:
            break
        next_hook_y = ncy - hook_dy
        rehooked = False
        for margin in (0.025, 0.015, 0.008):
            cand_x = ncx + 0.02 + margin - hook_dx_inner
            if math.hypot(cand_x - base_x, next_hook_y - base_y) < min_tcp_dist:
                continue
            ok_above = False
            for lz in (chosen_lift_z, down_z + 0.05):
                if robot.move([cand_x, next_hook_y, lz], 0.0):
                    chosen_lift_z = lz
                    ok_above = True
                    break
            if ok_above:
                if robot.move([cand_x, next_hook_y, down_z], 0.0):
                    hook_x = cand_x
                    hook_y = next_hook_y
                    rehooked = True
                    break
                robot.move([cand_x, next_hook_y, chosen_lift_z], 0.0)
        if not rehooked:
            break