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
    tz = float(ctx['tool_xyz'][2])

    def step_move(cx, cy, cz, tx, ty, tz_target, max_step=0.03):
        sx, sy, sz = (cx, cy, cz)
        dx = tx - sx
        dy = ty - sy
        dz = tz_target - sz
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        if dist < 0.0001:
            return (cx, cy, cz, True)
        steps = max(1, int(math.ceil(dist / max_step)))
        for i in range(1, steps + 1):
            frac = i / float(steps)
            nx = sx + dx * frac
            ny = sy + dy * frac
            nz = sz + dz * frac
            if robot.move([nx, ny, nz], 0.0):
                cx, cy, cz = (nx, ny, nz)
            else:
                mx = 0.5 * (cx + nx)
                my = 0.5 * (cy + ny)
                mz = 0.5 * (cz + nz)
                sub = math.sqrt((nx - cx) ** 2 + (ny - cy) ** 2 + (nz - cz) ** 2)
                if sub > 0.008 and robot.move([mx, my, mz], 0.0):
                    cx, cy, cz = (mx, my, mz)
                    if robot.move([nx, ny, nz], 0.0):
                        cx, cy, cz = (nx, ny, nz)
                        continue
                return (cx, cy, cz, False)
        return (cx, cy, cz, True)

    def lift_safe(cx, cy, cz):
        for lz in (lift_z, tz + 0.08, tz + 0.07):
            if lz <= cz + 0.0001:
                continue
            cx, cy, cz, ok = step_move(cx, cy, cz, cx, cy, lz, max_step=0.035)
            if ok:
                return (cx, cy, cz, True)
        return (cx, cy, cz, cz >= tz + 0.068)
    curr_x, curr_y, curr_z = (hook_x, hook_y, down_z)
    for attempt, desired_dist in enumerate((0.48, 0.45, 0.43)):
        cube_y = hook_y + hook_dy
        dy_base = abs(cube_y - base_y)
        if dy_base < desired_dist:
            target_cx = base_x + math.sqrt(desired_dist * desired_dist - dy_base * dy_base)
        else:
            target_cx = base_x + 0.18
        target_x = target_cx + 0.02 - hook_dx_inner
        min_tcp_x = max(base_x + 0.22, base_x + math.sqrt(max(0.0, 0.34 * 0.34 - (hook_y - base_y) ** 2)))
        if target_x < min_tcp_x:
            target_x = min_tcp_x
        if target_x > curr_x:
            target_x = curr_x
        if curr_x - target_x > 0.001:
            curr_x, curr_y, curr_z, ok_pull = step_move(curr_x, curr_y, curr_z, target_x, curr_y, down_z, max_step=0.03)
        curr_x, curr_y, curr_z, ok_lift = lift_safe(curr_x, curr_y, curr_z)
        curr_x, curr_y, curr_z, ok_ret = step_move(curr_x, curr_y, curr_z, curr_x, hook_y - 0.1, curr_z, max_step=0.035)
        if not ok_ret and abs(curr_y - hook_y) < 0.04:
            curr_x, curr_y, curr_z, ok_ret = step_move(curr_x, curr_y, curr_z, curr_x + 0.06, curr_y, curr_z, max_step=0.03)
            if not ok_ret:
                curr_x, curr_y, curr_z, ok_ret = step_move(curr_x, curr_y, curr_z, curr_x, hook_y + 0.08, curr_z, max_step=0.035)
        res = robot.find_color('blue')
        if res is None:
            break
        new_cube_xyz = res[0]
        ncx, ncy = (float(new_cube_xyz[0]), float(new_cube_xyz[1]))
        dist_from_base = math.hypot(ncx - base_x, ncy - base_y)
        if dist_from_base < 0.56 or attempt == 2:
            break
        new_hook_y = ncy - hook_dy
        rehooked = False
        if curr_z < tz + 0.068:
            curr_x, curr_y, curr_z, ok_lift = lift_safe(curr_x, curr_y, curr_z)
        safe_z = max(curr_z, tz + 0.07)
        alt_z = tz + 0.075
        z_candidates = [safe_z]
        if abs(alt_z - safe_z) > 0.008:
            z_candidates.append(alt_z)
        for margin in (0.025, 0.015, 0.008):
            cand_x = ncx + 0.02 + margin - hook_dx_inner
            for lz in z_candidates:
                if abs(curr_z - lz) > 0.001:
                    curr_x, curr_y, curr_z, ok_z = step_move(curr_x, curr_y, curr_z, curr_x, curr_y, lz, max_step=0.035)
                    if not ok_z:
                        continue
                curr_x, curr_y, curr_z, ok_x = step_move(curr_x, curr_y, curr_z, cand_x, curr_y, curr_z, max_step=0.035)
                if not ok_x:
                    continue
                curr_x, curr_y, curr_z, ok_y = step_move(curr_x, curr_y, curr_z, cand_x, new_hook_y, curr_z, max_step=0.035)
                if not ok_y:
                    continue
                curr_x, curr_y, curr_z, ok_d = step_move(curr_x, curr_y, curr_z, cand_x, new_hook_y, down_z, max_step=0.03)
                if ok_d:
                    hook_x = cand_x
                    hook_y = new_hook_y
                    rehooked = True
                    break
                curr_x, curr_y, curr_z, ok_up = step_move(curr_x, curr_y, curr_z, cand_x, new_hook_y, lz, max_step=0.035)
            if rehooked:
                break
        if not rehooked:
            break