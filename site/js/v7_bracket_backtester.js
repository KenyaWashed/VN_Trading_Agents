/**
 * MAVE-Q v7 In-Browser VN T+2.5 Bracket Order Backtester (< 50ms)
 * Mirrors `src/vn_rsi/v7_production/paper_broker.py` (`VirtualPaperBroker`) mathematically.
 * Research Topic / Virtual Paper-Trading Prototype (100% Virtual VND — No Financial Advice).
 */
(function (root, factory) {
  if (typeof module === "object" && module.exports) {
    module.exports = factory();
  } else {
    root.V7BracketBacktester = factory();
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  function roundHoseTick(price) {
    var px = Math.max(100.0, Number(price));
    var step = 100.0;
    if (px < 10000.0) step = 10.0;
    else if (px < 50000.0) step = 50.0;
    return Math.round(Math.round(px / step) * step * 100) / 100;
  }

  function oneWayCostBps(side, exchange, notionalVnd, adv20dVnd, rules) {
    var commBps = rules.commBps !== undefined ? Number(rules.commBps) : 15.0;
    var sellTaxBps = rules.sellTaxBps !== undefined ? Number(rules.sellTaxBps) : 10.0;
    var buyTaxBps = rules.buyTaxBps !== undefined ? Number(rules.buyTaxBps) : 0.0;
    var halfSpreads = { HOSE: 12.0, HNX: 25.0, UPCOM: 45.0 };
    var ex = String(exchange || "HOSE").toUpperCase();
    var halfSpread = halfSpreads[ex] !== undefined ? halfSpreads[ex] : 20.0;
    var impactCoeff = rules.impactCoeffBps !== undefined ? Number(rules.impactCoeffBps) : 35.0;
    var safeAdv = Math.max(1e6, Number(adv20dVnd || 1e9));
    var part = Math.min(Math.max(0.0, Number(notionalVnd)) / safeAdv, 1.0);
    var taxBps = side === "sell" ? sellTaxBps : buyTaxBps;
    return commBps + taxBps + halfSpread + impactCoeff * Math.sqrt(part);
  }

  function roundStdDev(arr) {
    if (arr.length < 2) return 0.0;
    var sum = 0.0;
    for (var i = 0; i < arr.length; i++) sum += arr[i];
    var mean = sum / arr.length;
    var sq = 0.0;
    for (var j = 0; j < arr.length; j++) {
      var d = arr[j] - mean;
      sq += d * d;
    }
    return Math.sqrt(sq / (arr.length - 1));
  }

  /**
   * Exact single- or multi-symbol ticket replay over bar snapshots (Parity-tested with VirtualPaperBroker).
   * @param {Array<Object>} tradingDays - Array of { date, barsBySymbol: { [sym]: DayBar }, pendingTickets: Array }
   * @param {Object} opts - { initialCapitalVnd, maxPositions, minHoldBars, commBps, sellTaxBps, enforceT25 }
   */
  function simulateTicketsSeries(tradingDays, opts) {
    opts = opts || {};
    var initialCap = Number(opts.initialCapitalVnd || 1000000000.0);
    var maxPositions = Math.max(1, Number(opts.maxPositions || 6));
    var intradaySameDay = Boolean(opts.intradaySameDay);
    var v8PyramidMode = Boolean(opts.v8PyramidMode);
    var enforceT25 = intradaySameDay ? false : (opts.enforceT25 !== undefined ? Boolean(opts.enforceT25) : true);
    var minHoldBars = enforceT25 ? Number(opts.minHoldBars !== undefined ? opts.minHoldBars : 3) : 1;
    var maxAdvPart = Number(opts.maxAdvParticipation !== undefined ? opts.maxAdvParticipation : 0.05);
    var rules = {
      commBps: opts.commBps !== undefined ? Number(opts.commBps) : 15.0,
      sellTaxBps: opts.sellTaxBps !== undefined ? Number(opts.sellTaxBps) : 10.0,
      buyTaxBps: 0.0,
      impactCoeffBps: opts.impactCoeffBps !== undefined ? Number(opts.impactCoeffBps) : 35.0
    };

    var cashVnd = initialCap;
    var realizedPnlVnd = 0.0;
    var peakNavVnd = initialCap;
    var maxDrawdown = 0.0;
    var positions = {}; // sym -> position obj
    var equityCurve = [];
    var tradeLog = [];
    var lossDayStreak = 0;
    var cooldownSessionsLeft = 0;
    var riskPctPerTrade = opts.riskPctPerTrade !== undefined ? Number(opts.riskPctPerTrade) : 0.0320;
    var eventCounts = {
      BUY_FILLED: 0,
      CANCELLED_FOMO_GAP: 0,
      CANCELLED_CEILING_LOCK: 0,
      CANCELLED_OUT_OF_ZONE: 0,
      GATE_REJECTED: 0,
      COOL_DOWN_SKIP: 0,
      TP1_PARTIAL: 0,
      TP2_PARTIAL: 0,
      TP2_FULL: 0,
      TP3_FULL: 0,
      BREAKEVEN_STOP: 0,
      PROFIT_LOCK_STOP: 0,
      EOD_SAME_DAY_CLOSE: 0,
      TRAILING_STOP: 0,
      SL_INTRADAY: 0,
      SL_HARD: 0,
      SL_GAP_DOWN: 0,
      LOCKED_T25: 0,
      FLOOR_TRAPPED: 0
    };

    function computeVnRiskShares(equityVnd, riskPct, entryPrice, stopLossPrice) {
      var riskBudget = Math.max(0.0, Number(equityVnd) * Number(riskPct));
      var priceRisk = Math.max(50.0, Number(entryPrice) - Number(stopLossPrice));
      var feePerShare = Number(entryPrice) * 0.0055;
      var unitLoss = priceRisk + feePerShare;
      var rawShares = Math.floor(riskBudget / Math.max(50.0, unitLoss));
      return Math.max(100, Math.floor(rawShares / 100) * 100);
    }

    function currentNav(barsToday) {
      var eq = 0.0;
      var syms = Object.keys(positions);
      for (var i = 0; i < syms.length; i++) {
        var sym = syms[i];
        var pos = positions[sym];
        var totSh = 0;
        var sumCost = 0.0;
        for (var k = 0; k < pos.lots.length; k++) {
          totSh += pos.lots[k].shares;
          sumCost += pos.lots[k].shares * pos.lots[k].entryPrice;
        }
        var avgE = totSh > 0 ? sumCost / totSh : 0.0;
        var px = barsToday[sym] ? barsToday[sym].close : avgE;
        eq += totSh * px;
      }
      return cashVnd + eq;
    }

    function sellAvailable(pos, sharesToSell, execPrice, barDate, bar, reason) {
      if (sharesToSell <= 0) return 0.0;
      var sold = 0;
      var costBasisSold = 0.0;
      var newLots = [];
      for (var i = 0; i < pos.lots.length; i++) {
        var lot = pos.lots[i];
        if (lot.status === "AVAILABLE_T25" && sold < sharesToSell) {
          var take = Math.min(lot.shares, sharesToSell - sold);
          sold += take;
          costBasisSold += take * lot.entryPrice;
          var rem = lot.shares - take;
          if (rem > 0) {
            lot.shares = rem;
            newLots.push(lot);
          }
        } else {
          newLots.push(lot);
        }
      }
      pos.lots = newLots;
      if (sold <= 0) return 0.0;

      var grossProceeds = sold * execPrice;
      var cBps = oneWayCostBps("sell", bar.exchange || "HOSE", grossProceeds, bar.adv20d || 1e9, rules);
      var feeVnd = grossProceeds * (cBps / 10000.0);
      var netProceeds = grossProceeds - feeVnd;
      var pnlVnd = netProceeds - costBasisSold;

      cashVnd += netProceeds;
      realizedPnlVnd += pnlVnd;
      eventCounts[reason] = (eventCounts[reason] || 0) + 1;
      tradeLog.push({
        date: barDate,
        symbol: pos.symbol,
        side: "SELL",
        reason: reason,
        shares: sold,
        price: Math.round(execPrice * 100) / 100,
        feeVnd: Math.round(feeVnd),
        pnlVnd: Math.round(pnlVnd),
        pnlPct: Math.round((pnlVnd / Math.max(1.0, costBasisSold)) * 10000) / 10000
      });
      return pnlVnd;
    }

    for (var dayIdx = 0; dayIdx < tradingDays.length; dayIdx++) {
      var day = tradingDays[dayIdx];
      var dStr = String(day.date);
      var barsToday = day.barsBySymbol || {};
      var pending = day.pendingTickets || [];

      if (intradaySameDay) {
        // v7.2 Same-Day Intraday Lifecycle (`Open -> TP1(1R)/TP2(2R)/TP3(3R)/SL -> EOD ATC Close`)
        var navStart = currentNav(barsToday);
        var dailyPnl = 0.0;
        var carrySyms = Object.keys(positions);
        for (var cIdx = 0; cIdx < carrySyms.length; cIdx++) {
          var cSym = carrySyms[cIdx];
          var cPos = positions[cSym];
          var cBar = barsToday[cSym];
          if (!cBar || cBar.isHalted) continue;
          var cFlrLock = Boolean(cBar.hitFloor) || (cBar.open <= cBar.floor * 1.001 && cBar.close <= cBar.floor * 1.001);
          if (cFlrLock) {
            eventCounts.FLOOR_TRAPPED += 1;
            continue;
          }
          var cTot = 0;
          for (var cl = 0; cl < cPos.lots.length; cl++) {
            cPos.lots[cl].status = "AVAILABLE_T25";
            cTot += cPos.lots[cl].shares;
          }
          dailyPnl += sellAvailable(cPos, cTot, cBar.open, dStr, cBar, "EOD_SAME_DAY_CLOSE");
          delete positions[cSym];
        }

        var inCooldown = cooldownSessionsLeft > 0;
        if (inCooldown) cooldownSessionsLeft -= 1;

        var todayFilled = 0;
        for (var itIdx = 0; itIdx < pending.length; itIdx++) {
          var itkt = pending[itIdx];
          if (itkt.action !== "BUY_BRACKET") continue;
          if (positions[itkt.symbol]) continue;
          var ib = barsToday[itkt.symbol];
          if (!ib || ib.isHalted) continue;
          if (ib.hitCeiling || ib.open >= ib.ceiling * 0.998) {
            eventCounts.CANCELLED_CEILING_LOCK += 1;
            continue;
          }
          if (ib.open > itkt.entryHigh) {
            eventCounts.CANCELLED_FOMO_GAP += 1;
            continue;
          }
          if (ib.open < itkt.entryLow) {
            eventCounts.CANCELLED_OUT_OF_ZONE += 1;
            continue;
          }
          if (!(ib.low <= itkt.entryHigh && ib.high >= itkt.entryLow)) {
            eventCounts.CANCELLED_OUT_OF_ZONE += 1;
            continue;
          }

          var iRawFill = Math.min(Math.max(ib.open, itkt.entryLow), itkt.entryHigh);
          iRawFill = Math.max(ib.low, Math.min(ib.high, iRawFill));
          var iFillPx = roundHoseTick(iRawFill);

          // 7-Gate Intraday Risk Check (`tradingbot` parity)
          var midE = 0.5 * (itkt.entryLow + itkt.entryHigh);
          var eWidth = midE > 0 ? (itkt.entryHigh - itkt.entryLow) / midE : 999.0;
          var slDistPct = midE > 0 ? (midE - itkt.stopLossPrice) / midE : -1.0;
          var slDistAbs = Math.max(50.0, iFillPx - itkt.stopLossPrice);
          var ceilRoom = ib.ceiling - iFillPx;
          if (inCooldown || lossDayStreak >= 3) {
            eventCounts.COOL_DOWN_SKIP += 1;
            continue;
          }
          if (
            eWidth < 0 || eWidth > 0.0480 ||
            slDistPct < 0.0055 || slDistPct > 0.0550 ||
            itkt.tp1Price <= itkt.entryHigh || itkt.tp1Price > ib.ceiling * 1.0001 ||
            dailyPnl <= -0.025 * (navStart + dailyPnl) ||
            (Object.keys(positions).length + todayFilled >= maxPositions) ||
            ceilRoom < 0.55 * slDistAbs
          ) {
            eventCounts.GATE_REJECTED += 1;
            continue;
          }

          var gateShares = computeVnRiskShares(navStart + dailyPnl, riskPctPerTrade, iFillPx, itkt.stopLossPrice);
          var iSlotsFree = Math.max(1, maxPositions - (Object.keys(positions).length + todayFilled));
          var iBudget = Math.min(cashVnd * 0.985, (navStart / maxPositions) * 1.15);
          iBudget = Math.min(iBudget, (cashVnd / iSlotsFree) * 1.25);
          var iMaxAdv = maxAdvPart * Math.max(ib.adv20d || 1e9, 1e8);
          var riskSizedVnd = gateShares * iFillPx;
          if ((itkt.positionSizeShares || 0) >= 100) {
            riskSizedVnd = Math.min(riskSizedVnd, Number(itkt.positionSizeShares) * iFillPx);
          }
          var iTargetNotional = Math.min(iBudget, iMaxAdv, riskSizedVnd);

          var iEstBps = oneWayCostBps("buy", ib.exchange || "HOSE", iTargetNotional, ib.adv20d || 1e9, rules);
          var iAfford = Math.min(iTargetNotional, cashVnd / (1.0 + iEstBps / 10000.0));
          var iShares = Math.floor(Math.max(0.0, iAfford) / iFillPx / 100) * 100;
          if (iShares < 100) continue;

          var iNotional = iShares * iFillPx;
          var iBuyBps = oneWayCostBps("buy", ib.exchange || "HOSE", iNotional, ib.adv20d || 1e9, rules);
          var iFeeBuy = iNotional * (iBuyBps / 10000.0);
          if (iNotional + iFeeBuy > cashVnd) continue;

          cashVnd -= (iNotional + iFeeBuy);
          dailyPnl -= iFeeBuy;
          todayFilled += 1;
          var tp1 = itkt.tp1Price;
          var tp2 = itkt.tp2Price;
          var tp3 = itkt.tp3Price && itkt.tp3Price > tp2 ? itkt.tp3Price : roundHoseTick(Math.min(ib.ceiling * 0.998, tp2 + Math.max(50.0, tp2 - tp1)));
          var iPos = {
            symbol: itkt.symbol,
            lots: [{ shares: iShares, buyDate: dStr, buyDayIdx: dayIdx, entryPrice: iFillPx, status: "AVAILABLE_T25" }],
            tp1Price: tp1,
            tp2Price: tp2,
            tp3Price: tp3,
            slPrice: itkt.stopLossPrice,
            tp1Hit: false,
            tp2Hit: false
          };
          positions[itkt.symbol] = iPos;
          eventCounts.BUY_FILLED += 1;
          tradeLog.push({
            date: dStr,
            symbol: itkt.symbol,
            side: "BUY",
            reason: "BUY_FILLED",
            shares: iShares,
            price: iFillPx,
            feeVnd: Math.round(iFeeBuy),
            pnlVnd: 0,
            pnlPct: 0.0
          });

          if (Boolean(ib.hitFloor) && ib.close <= ib.floor * 1.001) {
            eventCounts.FLOOR_TRAPPED += 1;
            continue;
          }

          var curSl = iPos.slPrice;
          var dnSwing = Math.max(0.0, iFillPx - ib.low);
          var upSwing = Math.max(0.0, ib.high - iFillPx);
          var slFirst = (ib.low <= curSl) && ((ib.close < iFillPx) || (dnSwing >= upSwing));

          function remShares(p) {
            var s = 0;
            for (var k = 0; k < p.lots.length; k++) s += p.lots[k].shares;
            return s;
          }

          if (slFirst) {
            dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, Math.min(iFillPx, curSl)), dStr, ib, "SL_INTRADAY");
          } else {
            if (ib.high >= tp1 && remShares(iPos) >= 100) {
              var half1 = Math.floor(remShares(iPos) / 2 / 100) * 100;
              var q1 = half1 >= 100 ? half1 : remShares(iPos);
              dailyPnl += sellAvailable(iPos, q1, Math.min(ib.ceiling, Math.max(iFillPx, tp1)), dStr, ib, "TP1_PARTIAL");
              iPos.tp1Hit = true;
              curSl = Math.max(curSl, roundHoseTick(iFillPx * 1.0025));
            }
            if (ib.high >= tp2 && remShares(iPos) >= 100) {
              var half2 = Math.floor(remShares(iPos) / 2 / 100) * 100;
              var q2 = half2 >= 100 ? half2 : remShares(iPos);
              var rTp2 = q2 < remShares(iPos) ? "TP2_PARTIAL" : "TP2_FULL";
              dailyPnl += sellAvailable(iPos, q2, Math.min(ib.ceiling, Math.max(tp1, tp2)), dStr, ib, rTp2);
              iPos.tp2Hit = true;
              curSl = Math.max(curSl, tp1);
            }
            if (ib.high >= tp3 && remShares(iPos) >= 100) {
              dailyPnl += sellAvailable(iPos, remShares(iPos), Math.min(ib.ceiling, Math.max(tp2, tp3)), dStr, ib, "TP3_FULL");
            }
            if (remShares(iPos) >= 100) {
              if (iPos.tp2Hit && ib.close <= curSl) {
                dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, curSl), dStr, ib, "PROFIT_LOCK_STOP");
              } else if (iPos.tp1Hit && ib.close <= curSl) {
                dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, curSl), dStr, ib, "BREAKEVEN_STOP");
              } else if (!iPos.tp1Hit && ib.low <= curSl) {
                dailyPnl += sellAvailable(iPos, remShares(iPos), Math.max(ib.floor, Math.min(iFillPx, curSl)), dStr, ib, "SL_INTRADAY");
              } else {
                dailyPnl += sellAvailable(iPos, remShares(iPos), ib.close, dStr, ib, "EOD_SAME_DAY_CLOSE");
              }
            }
          }
          if (remShares(iPos) <= 0) delete positions[itkt.symbol];
        }

        if (todayFilled > 0) {
          if (dailyPnl < 0.0) {
            lossDayStreak += 1;
            if (lossDayStreak >= 3) {
              cooldownSessionsLeft = 1;
              lossDayStreak = 0;
            }
          } else if (dailyPnl > 0.0) {
            lossDayStreak = 0;
          }
        }

        var iEodNav = currentNav(barsToday);
        peakNavVnd = Math.max(peakNavVnd, iEodNav);
        var iDd = (iEodNav - peakNavVnd) / Math.max(1.0, peakNavVnd);
        maxDrawdown = Math.min(maxDrawdown, iDd);
        equityCurve.push({
          date: dStr,
          navVnd: Math.round(iEodNav),
          cashVnd: Math.round(cashVnd),
          drawdown: Math.round(iDd * 100000) / 100000
        });
        continue;
      }

      // 1. Advance T+2.5 settlement stages
      var openSyms = Object.keys(positions);
      for (var s0 = 0; s0 < openSyms.length; s0++) {
        var pos0 = positions[openSyms[s0]];
        for (var l0 = 0; l0 < pos0.lots.length; l0++) {
          var lot0 = pos0.lots[l0];
          var elapsed = dayIdx - lot0.buyDayIdx;
          if (!enforceT25 || elapsed >= minHoldBars) {
            lot0.status = "AVAILABLE_T25";
          } else if (elapsed === 2) {
            lot0.status = "PENDING_T2";
          } else if (elapsed === 1) {
            lot0.status = "PENDING_T1";
          } else {
            lot0.status = "PENDING_T0";
          }
        }
      }

      // 2. Exits
      for (var s1 = 0; s1 < openSyms.length; s1++) {
        var sym = openSyms[s1];
        var pos = positions[sym];
        var bar = barsToday[sym];
        if (!bar || bar.isHalted) continue;

        var avail = 0;
        var totSh = 0;
        var sumCost = 0.0;
        for (var l1 = 0; l1 < pos.lots.length; l1++) {
          totSh += pos.lots[l1].shares;
          sumCost += pos.lots[l1].shares * pos.lots[l1].entryPrice;
          if (pos.lots[l1].status === "AVAILABLE_T25") avail += pos.lots[l1].shares;
        }
        var avgEntry = totSh > 0 ? sumCost / totSh : 0.0;
        var isFloorLocked = Boolean(bar.hitFloor) || (bar.open <= bar.floor * 1.001 && bar.close <= bar.floor * 1.001);
        var slTouched = bar.open <= pos.slPrice || bar.low <= pos.slPrice;

        if (avail < 100) {
          if (slTouched) {
            eventCounts.LOCKED_T25 += 1;
          }
          continue;
        }
        if (isFloorLocked) {
          if (slTouched || pos.tp1Hit) {
            eventCounts.FLOOR_TRAPPED += 1;
          }
          continue;
        }

        if (v8PyramidMode) {
          var tp2WasHit = Boolean(pos.tp2Hit);
          var beLocked = pos.slPrice >= avgEntry * 1.008;
          function availRem(p) {
            var s = 0;
            for (var li = 0; li < p.lots.length; li++) {
              if (p.lots[li].status === "AVAILABLE_T25") s += p.lots[li].shares;
            }
            return s;
          }
          if (bar.open <= pos.slPrice) {
            var rsnOpen = pos.tp2Hit ? "PROFIT_LOCK_STOP" : (beLocked ? "BREAKEVEN_STOP" : "SL_GAP_DOWN");
            sellAvailable(pos, avail, bar.open, dStr, bar, rsnOpen);
          } else if (bar.low <= pos.slPrice) {
            var rsnLow = pos.tp2Hit ? "PROFIT_LOCK_STOP" : (beLocked ? "BREAKEVEN_STOP" : "SL_HARD");
            var slFillV8 = Math.max(bar.floor, Math.min(bar.high, pos.slPrice));
            sellAvailable(pos, avail, slFillV8, dStr, bar, rsnLow);
          } else if (tp2WasHit && pos.peakPrice > 0.0 && bar.low <= Math.max(pos.slPrice, roundHoseTick(pos.peakPrice * (1.0 - pos.trailingStopPct)))) {
            var trailPxV8 = Math.max(pos.slPrice, roundHoseTick(pos.peakPrice * (1.0 - pos.trailingStopPct)));
            var trailFillV8 = Math.max(bar.floor, bar.open < trailPxV8 ? Math.min(bar.open, trailPxV8) : trailPxV8);
            sellAvailable(pos, avail, trailFillV8, dStr, bar, "TRAILING_STOP");
          } else {
            if (!pos.tp1Hit && bar.high >= pos.tp1Price) {
              var q1V8 = avail >= 500
                ? Math.max(100, Math.floor((avail * 0.20) / 100) * 100)
                : (avail >= 400 ? Math.max(100, Math.floor((avail * 0.25) / 100) * 100) : Math.max(100, Math.floor(avail / 2 / 100) * 100));
              q1V8 = Math.min(q1V8, avail);
              var tp1FillV8 = Math.min(bar.ceiling, Math.max(bar.open, pos.tp1Price));
              sellAvailable(pos, q1V8, tp1FillV8, dStr, bar, "TP1_PARTIAL");
              pos.tp1Hit = true;
              pos.peakPrice = Math.max(pos.peakPrice || 0.0, bar.high);
            }
            var rem1 = availRem(pos);
            if (!pos.tp2Hit && pos.tp1Hit && rem1 >= 200 && bar.high >= pos.tp2Price) {
              var q2V8 = Math.min(rem1, Math.max(100, Math.floor((rem1 * 0.45) / 100) * 100));
              var tp2FillV8 = Math.min(bar.ceiling, Math.max(bar.open, pos.tp2Price));
              sellAvailable(pos, q2V8, tp2FillV8, dStr, bar, q2V8 < rem1 ? "TP2_PARTIAL" : "TP2_FULL");
              pos.tp2Hit = true;
              pos.slPrice = Math.max(pos.slPrice, roundHoseTick(avgEntry * 1.010), pos.tp1Price);
              pos.peakPrice = Math.max(pos.peakPrice || 0.0, bar.high);
            }
            var rem2 = availRem(pos);
            var tp3PxV8 = pos.tp3Price && pos.tp3Price > pos.tp2Price ? pos.tp3Price : pos.tp2Price * 1.08;
            if (rem2 >= 100 && bar.high >= tp3PxV8) {
              sellAvailable(pos, rem2, Math.min(bar.ceiling, Math.max(bar.open, tp3PxV8)), dStr, bar, "TP3_FULL");
            }
          }
        } else if (bar.open <= pos.slPrice) {
          sellAvailable(pos, avail, bar.open, dStr, bar, "SL_GAP_DOWN");
        } else if (bar.low <= pos.slPrice) {
          var slFill = Math.max(bar.floor, Math.min(bar.high, pos.slPrice));
          sellAvailable(pos, avail, slFill, dStr, bar, "SL_HARD");
        } else if (pos.tp1Hit && pos.peakPrice > 0.0 && bar.low <= pos.peakPrice * (1.0 - pos.trailingStopPct)) {
          var trailPx = pos.peakPrice * (1.0 - pos.trailingStopPct);
          var trailFill = Math.max(bar.floor, bar.open < trailPx ? Math.min(bar.open, trailPx) : trailPx);
          sellAvailable(pos, avail, trailFill, dStr, bar, "TRAILING_STOP");
        } else if (bar.high >= pos.tp2Price) {
          var tp2Fill = Math.min(bar.ceiling, Math.max(bar.open, pos.tp2Price));
          sellAvailable(pos, avail, tp2Fill, dStr, bar, "TP2_FULL");
        } else if (!pos.tp1Hit && bar.high >= pos.tp1Price) {
          var halfLots = Math.floor(avail / 2 / 100) * 100;
          var sellQty = halfLots >= 100 ? halfLots : avail;
          var tp1Fill = Math.min(bar.ceiling, Math.max(bar.open, pos.tp1Price));
          sellAvailable(pos, sellQty, tp1Fill, dStr, bar, "TP1_PARTIAL");
          pos.tp1Hit = true;
          pos.slPrice = Math.max(pos.slPrice, roundHoseTick(avgEntry * 1.002));
          pos.peakPrice = Math.max(pos.peakPrice, bar.high);
        }

        var remSh = 0;
        for (var l2 = 0; l2 < pos.lots.length; l2++) remSh += pos.lots[l2].shares;
        if (remSh <= 0) {
          delete positions[sym];
        } else if (pos.tp1Hit) {
          pos.peakPrice = Math.max(pos.peakPrice, bar.high);
        }
      }

      // 3. Entries from t-1 BUY_BRACKET tickets
      for (var tIdx = 0; tIdx < pending.length; tIdx++) {
        var tkt = pending[tIdx];
        if (tkt.action !== "BUY_BRACKET") continue;
        if (Object.keys(positions).length >= maxPositions) break;
        if (positions[tkt.symbol]) continue;
        var b = barsToday[tkt.symbol];
        if (!b || b.isHalted) continue;
        if (b.hitCeiling || b.open >= b.ceiling * 0.998) {
          eventCounts.CANCELLED_CEILING_LOCK += 1;
          continue;
        }
        if (b.open > tkt.entryHigh) {
          eventCounts.CANCELLED_FOMO_GAP += 1;
          continue;
        }
        if (!(b.low <= tkt.entryHigh && b.high >= tkt.entryLow)) {
          eventCounts.CANCELLED_OUT_OF_ZONE += 1;
          continue;
        }

        var rawFill = Math.min(Math.max(b.open, tkt.entryLow), tkt.entryHigh);
        rawFill = Math.max(b.low, Math.min(b.high, rawFill));
        var fillPx = roundHoseTick(rawFill);

        var slotsFree = Math.max(1, maxPositions - Object.keys(positions).length);
        var navNow = currentNav(barsToday);
        var budgetVnd = Math.min(cashVnd * 0.985, (navNow / maxPositions) * 1.05);
        budgetVnd = Math.min(budgetVnd, (cashVnd / slotsFree) * 1.35);
        var maxAdvVnd = maxAdvPart * Math.max(b.adv20d || 1e9, 1e8);
        var targetNotional = Math.min(budgetVnd, maxAdvVnd);
        if ((tkt.positionSizeShares || 0) >= 100) {
          targetNotional = Math.min(targetNotional, Number(tkt.positionSizeShares) * fillPx);
        }

        var estCostBps = oneWayCostBps("buy", b.exchange || "HOSE", targetNotional, b.adv20d || 1e9, rules);
        var affordable = Math.min(targetNotional, cashVnd / (1.0 + estCostBps / 10000.0));
        var shares = Math.floor(Math.max(0.0, affordable) / fillPx / 100) * 100;
        if (shares < 100) continue;

        var notional = shares * fillPx;
        var cBpsBuy = oneWayCostBps("buy", b.exchange || "HOSE", notional, b.adv20d || 1e9, rules);
        var feeBuy = notional * (cBpsBuy / 10000.0);
        var totalDebit = notional + feeBuy;
        if (totalDebit > cashVnd) continue;

        cashVnd -= totalDebit;
        positions[tkt.symbol] = {
          symbol: tkt.symbol,
          lots: [
            {
              shares: shares,
              buyDate: dStr,
              buyDayIdx: dayIdx,
              entryPrice: fillPx,
              status: enforceT25 ? "PENDING_T0" : "AVAILABLE_T25"
            }
          ],
          tp1Price: tkt.tp1Price,
          tp2Price: tkt.tp2Price,
          tp3Price: tkt.tp3Price || tkt.tp2Price,
          slPrice: tkt.stopLossPrice,
          trailingStopPct: tkt.trailingStopPct || 0.045,
          tp1Hit: false,
          tp2Hit: false,
          peakPrice: b.high
        };
        eventCounts.BUY_FILLED += 1;
        tradeLog.push({
          date: dStr,
          symbol: tkt.symbol,
          side: "BUY",
          reason: "BUY_FILLED",
          shares: shares,
          price: fillPx,
          feeVnd: Math.round(feeBuy),
          pnlVnd: 0,
          pnlPct: 0.0
        });
      }

      // 4. Mark-to-market EOD NAV
      var eodNav = currentNav(barsToday);
      peakNavVnd = Math.max(peakNavVnd, eodNav);
      var dd = (eodNav - peakNavVnd) / Math.max(1.0, peakNavVnd);
      maxDrawdown = Math.min(maxDrawdown, dd);
      equityCurve.push({
        date: dStr,
        navVnd: Math.round(eodNav),
        cashVnd: Math.round(cashVnd),
        drawdown: Math.round(dd * 100000) / 100000
      });
    }

    var finalNav = equityCurve.length > 0 ? equityCurve[equityCurve.length - 1].navVnd : cashVnd;
    var rets = [];
    for (var rIdx = 1; rIdx < equityCurve.length; rIdx++) {
      var prevN = Math.max(1.0, equityCurve[rIdx - 1].navVnd);
      rets.push((equityCurve[rIdx].navVnd - prevN) / prevN);
    }
    var meanRet = 0.0;
    for (var mIdx = 0; mIdx < rets.length; mIdx++) meanRet += rets[mIdx];
    meanRet = rets.length > 0 ? meanRet / rets.length : 0.0;
    var sdRet = roundStdDev(rets);
    var sharpe = sdRet > 1e-10 ? (meanRet / sdRet) * Math.sqrt(252.0) : 0.0;
    var totalRetPct = (finalNav / initialCap - 1.0) * 100.0;
    var sells = tradeLog.filter(function (t) {
      return t.side === "SELL";
    });
    var wins = sells.filter(function (t) {
      return t.pnlVnd > 0;
    }).length;

    return {
      finalNavVnd: Math.round(finalNav),
      cashVnd: Math.round(cashVnd),
      realizedPnlVnd: Math.round(realizedPnlVnd),
      totalReturnPct: Math.round(totalRetPct * 100) / 100,
      netSharpe: Math.round(sharpe * 1000) / 1000,
      maxDrawdownPct: Math.round(maxDrawdown * 10000) / 100,
      winRatePct: sells.length > 0 ? Math.round((wins / sells.length) * 10000) / 100 : 0.0,
      tradesClosed: sells.length,
      eventCounts: eventCounts,
      equityCurve: equityCurve,
      tradeLog: tradeLog
    };
  }

  /**
   * MAVE-Q v8.1 / v9.0 Multi-Market Micro-Capital Broker (`100,000 VND` -> `1B VND`).
   * Exact mathematical mirror of `src/vn_rsi/v8_multimarket/micro_scalp_broker.py` (`MultiMarketMicroBroker`).
   */
  var DEFAULT_GLOBAL_SPECS = {
    SPY: { symbol: "SPY", market_pool: "US_MACRO_MSCI", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 3.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    QQQ: { symbol: "QQQ", market_pool: "US_MACRO_MSCI", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 3.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    URTH: { symbol: "URTH", market_pool: "US_MACRO_MSCI", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 4.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    ACWI: { symbol: "ACWI", market_pool: "US_MACRO_MSCI", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 4.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    EEM: { symbol: "EEM", market_pool: "US_MACRO_MSCI", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 4.5, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    MSCI: { symbol: "MSCI", market_pool: "US_MACRO_MSCI", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 5.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    NVDA: { symbol: "NVDA", market_pool: "US_MACRO_MSCI", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 4.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    MSFT: { symbol: "MSFT", market_pool: "US_MACRO_MSCI", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 3.5, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    AAPL: { symbol: "AAPL", market_pool: "US_MACRO_MSCI", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 3.5, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    GOOGL: { symbol: "GOOGL", market_pool: "US_MACRO_MSCI", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 3.5, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    GLD: { symbol: "GLD", market_pool: "SAFE_HAVEN_MACRO", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 3.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    SLV: { symbol: "SLV", market_pool: "SAFE_HAVEN_MACRO", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 4.5, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    XLV: { symbol: "XLV", market_pool: "SAFE_HAVEN_MACRO", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 3.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    BTC: { symbol: "BTC", market_pool: "CRYPTO_SPOT_24_7", currency: "USD", allow_fractional: true, min_lot_units: 1e-8, min_order_vnd: 2000, one_way_cost_bps: 10.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    ETH: { symbol: "ETH", market_pool: "CRYPTO_SPOT_24_7", currency: "USD", allow_fractional: true, min_lot_units: 1e-7, min_order_vnd: 2000, one_way_cost_bps: 10.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true },
    SOL: { symbol: "SOL", market_pool: "CRYPTO_SPOT_24_7", currency: "USD", allow_fractional: true, min_lot_units: 1e-6, min_order_vnd: 2000, one_way_cost_bps: 12.0, sell_tax_bps: 0.0, settlement_days: 0, allow_same_day_exit: true }
  };

  function getAssetSpec(sym, customSpecs) {
    if (customSpecs && customSpecs[sym]) return customSpecs[sym];
    if (DEFAULT_GLOBAL_SPECS[sym]) return DEFAULT_GLOBAL_SPECS[sym];
    return {
      symbol: sym,
      market_pool: "VN_HOSE_ODD_LOT",
      currency: "VND",
      allow_fractional: false,
      min_lot_units: 1.0,
      min_order_vnd: 14000.0,
      one_way_cost_bps: 40.0,
      sell_tax_bps: 10.0,
      settlement_days: 3,
      allow_same_day_exit: false
    };
  }

  function simulateMultiMarketMicroSeries(tradingDays, customSpecs, opts) {
    opts = opts || {};
    var initialCap = Number(opts.initialCapitalVnd || 100000.0);
    var maxPositions = Math.max(1, Number(opts.maxPositions || 3));
    var maxDdCeiling = Number(opts.maxDdCeiling !== undefined ? opts.maxDdCeiling : 0.085);
    var baseRiskPct = Number(opts.baseRiskPct !== undefined ? opts.baseRiskPct : 0.0165);
    var maxSlotFrac = Number(opts.maxSlotNotionalFrac !== undefined ? opts.maxSlotNotionalFrac : 0.36);
    var enableCppi = opts.enableCppiShield !== undefined ? Boolean(opts.enableCppiShield) : true;

    var cashVnd = initialCap;
    var peakNavVnd = initialCap;
    var maxDrawdown = 0.0;
    var realizedPnlVnd = 0.0;
    var totalExits = 0;
    var winningExits = 0;
    var positionsClosed = 0;
    var winningPositions = 0;
    var positions = {};
    var equityCurve = [];
    var tradeLog = [];
    var eventCounts = {
      BUY_LIMIT_FILLED: 0,
      SKIPPED_CPPI_SHIELD: 0,
      SKIPPED_UNAFFORDABLE_MICRO: 0,
      TP1_INTRADAY: 0,
      TP2_INTRADAY: 0,
      TP3_INTRADAY: 0,
      EOD_INTRADAY_SCALP: 0,
      TP1_SWING: 0,
      TP2_SWING: 0,
      TP3_SWING: 0,
      SWING_MEAN_REV: 0,
      PROFIT_LOCK_STOP: 0,
      TIME_STOP_EXIT: 0,
      SL_INTRADAY: 0,
      SL_GAP_DOWN: 0,
      SL_SWING: 0,
      VN_T25_LOCKED_HOLD: 0
    };

    function roundUnits(rawUnits, spec) {
      if (spec.allow_fractional) {
        var step = Number(spec.min_lot_units || 1e-6);
        var u = Math.floor(rawUnits / step) * step;
        var ur = Math.round(u * 1e8) / 1e8;
        return ur >= step ? ur : 0.0;
      }
      var lotStep = initialCap < 20000000.0 ? 1 : 100;
      var uInt = Math.floor(Math.floor(rawUnits) / lotStep) * lotStep;
      return uInt >= lotStep ? uInt : 0.0;
    }

    function oneWayCostRate(side, spec) {
      var bps = Number(spec.one_way_cost_bps || 40.0);
      if (!spec.allow_fractional && initialCap >= 20000000.0) {
        bps = Math.max(25.0, bps - 13.0);
      }
      if (side === "sell") bps += Number(spec.sell_tax_bps || 0.0);
      return bps / 10000.0;
    }

    function beBuf(spec) {
      var cb = oneWayCostRate("buy", spec);
      var cs = oneWayCostRate("sell", spec);
      return ((cb + cs) / Math.max(0.5, 1.0 - cs)) + 0.0038;
    }

    function curNav(barsToday) {
      var eq = 0.0;
      var ks = Object.keys(positions);
      for (var i = 0; i < ks.length; i++) {
        var sym = ks[i];
        var p = positions[sym];
        var px = barsToday[sym] ? barsToday[sym].close_vnd : p.entry_vnd;
        eq += p.units * px;
      }
      return cashVnd + eq;
    }

    function cppiMult(navNow) {
      if (!enableCppi) return 1.0;
      var ddAbs = Math.max(0.0, (peakNavVnd - navNow) / Math.max(1.0, peakNavVnd));
      if (ddAbs >= maxDdCeiling * 0.92) return 0.0;
      var rem = Math.max(0.0, (maxDdCeiling - ddAbs) / Math.max(1e-6, maxDdCeiling));
      return Math.min(1.0, Math.max(0.0, rem * rem));
    }

    function executeSell(pos, unitsToSell, execPxVnd, dateStr, reason) {
      var spec = getAssetSpec(pos.symbol, customSpecs);
      var sellU = Math.min(pos.units, unitsToSell);
      if (sellU < pos.units * 0.98) {
        sellU = roundUnits(sellU, spec);
        if (sellU <= 0.0) sellU = pos.units;
      } else {
        sellU = pos.units;
      }
      if (sellU <= 0.0) return 0.0;

      var gross = sellU * execPxVnd;
      var cs = oneWayCostRate("sell", spec);
      var cb = oneWayCostRate("buy", spec);
      var feeSell = gross * cs;
      var netProceeds = gross - feeSell;
      var costBasis = sellU * pos.entry_vnd * (1.0 + cb);
      var pnlVnd = netProceeds - costBasis;
      var pnlPct = pnlVnd / Math.max(1.0, costBasis);

      pos.units = Math.max(0.0, Math.round((pos.units - sellU) * 1e8) / 1e8);
      pos.cum_realized_pnl_vnd += pnlVnd;
      cashVnd += netProceeds;
      realizedPnlVnd += pnlVnd;

      totalExits += 1;
      if (pnlVnd > 0.0) winningExits += 1;
      eventCounts[reason] = (eventCounts[reason] || 0) + 1;

      if (pos.units <= 1e-8) {
        pos.units = 0.0;
        positionsClosed += 1;
        if (pos.cum_realized_pnl_vnd > 0.0) winningPositions += 1;
      }

      tradeLog.push({
        date: dateStr,
        symbol: pos.symbol,
        pool: pos.market_pool,
        side: "SELL",
        reason: reason,
        shares: sellU,
        price: Math.round(execPxVnd * 100) / 100,
        feeVnd: Math.round(feeSell * 100) / 100,
        pnlVnd: Math.round(pnlVnd * 100) / 100,
        pnlPct: Math.round(pnlPct * 100000) / 100000
      });
      return pnlVnd;
    }

    for (var dayIdx = 0; dayIdx < tradingDays.length; dayIdx++) {
      var day = tradingDays[dayIdx];
      var dStr = String(day.date);
      var barsToday = day.barsBySymbol || {};
      var pending = day.pendingTickets || [];

      var heldSyms = Object.keys(positions);
      var toRemove = [];
      for (var hs = 0; hs < heldSyms.length; hs++) {
        var symH = heldSyms[hs];
        var pos = positions[symH];
        var barH = barsToday[symH];
        if (!barH) continue;
        var specH = getAssetSpec(symH, customSpecs);
        var heldBars = dayIdx - pos.buy_bar_idx;

        if (specH.settlement_days > 0 && heldBars < specH.settlement_days) {
          if (barH.low_vnd <= pos.sl_vnd) eventCounts.VN_T25_LOCKED_HOLD += 1;
          continue;
        }
        var oPx = barH.open_vnd;
        var hPx = barH.high_vnd;
        var lPx = barH.low_vnd;
        var cPx = barH.close_vnd;
        var sma5Px = barH.sma5_vnd !== undefined ? barH.sma5_vnd : cPx;
        var bufH = beBuf(specH);

        if (oPx <= pos.sl_vnd) {
          executeSell(pos, pos.units, oPx, dStr, pos.tp3_hit ? "PROFIT_LOCK_STOP" : "SL_GAP_DOWN");
        } else if (lPx <= pos.sl_vnd) {
          executeSell(pos, pos.units, pos.sl_vnd, dStr, pos.tp3_hit ? "PROFIT_LOCK_STOP" : "SL_SWING");
        } else {
          if (!pos.tp1_hit && hPx >= pos.tp1_vnd) {
            if (!specH.allow_fractional && pos.units < 3.0) {
              executeSell(pos, pos.units, Math.max(oPx, pos.tp1_vnd), dStr, "TP1_SWING");
              pos.tp1_hit = true;
            } else {
              var q1 = pos.units * Math.min(0.75, Math.max(0.20, pos.tranche1_frac));
              executeSell(pos, q1, Math.max(oPx, pos.tp1_vnd), dStr, "TP1_SWING");
              pos.tp1_hit = true;
            }
          }
          if (pos.units > 0.0 && !pos.tp2_hit && hPx >= pos.tp2_vnd) {
            var q2 = (specH.allow_fractional || pos.units >= 3.0) ? pos.units * 0.34 : pos.units;
            executeSell(pos, q2, Math.max(oPx, pos.tp2_vnd), dStr, "TP2_SWING");
            pos.tp2_hit = true;
          }
          if (pos.units > 0.0 && !pos.tp3_hit && hPx >= pos.tp3_vnd) {
            var q3 = (specH.allow_fractional || pos.units >= 2.0) ? pos.units * 0.50 : pos.units;
            executeSell(pos, q3, Math.max(oPx, pos.tp3_vnd), dStr, "TP3_SWING");
            pos.tp3_hit = true;
            pos.sl_vnd = Math.max(pos.sl_vnd, pos.tp1_vnd, pos.entry_vnd * (1.0 + bufH + 0.0030));
          } else if (pos.units > 0.0 && cPx >= Math.max(sma5Px, pos.entry_vnd * (1.0 + bufH + 0.0020))) {
            executeSell(pos, pos.units, cPx, dStr, "SWING_MEAN_REV");
          } else if (pos.units > 0.0 && heldBars >= pos.max_hold_bars) {
            executeSell(pos, pos.units, cPx, dStr, "TIME_STOP_EXIT");
          }
        }
        if (pos.units <= 0.0) toRemove.push(symH);
      }
      for (var rm = 0; rm < toRemove.length; rm++) delete positions[toRemove[rm]];

      var navBefore = curNav(barsToday);
      var cm = cppiMult(navBefore);

      for (var ti = 0; ti < pending.length; ti++) {
        if (Object.keys(positions).length >= maxPositions) break;
        var tkt = pending[ti];
        if (positions[tkt.symbol]) continue;
        var barE = barsToday[tkt.symbol];
        if (!barE) continue;
        var specE = getAssetSpec(tkt.symbol, customSpecs);

        if (cm <= 0.05) {
          eventCounts.SKIPPED_CPPI_SHIELD += 1;
          continue;
        }
        var oE = barE.open_vnd;
        var hE = barE.high_vnd;
        var lE = barE.low_vnd;
        var cE = barE.close_vnd;
        if (oE <= tkt.sl_vnd || lE > tkt.entry_limit_vnd) continue;

        var fillPx = Math.min(oE, tkt.entry_limit_vnd);
        if (fillPx <= tkt.sl_vnd * 1.002) continue;

        var cbE = oneWayCostRate("buy", specE);
        var csE = oneWayCostRate("sell", specE);
        var bufE = beBuf(specE);

        var riskBudget = navBefore * baseRiskPct * cm;
        var unitRisk = Math.max(fillPx * 0.008, (fillPx - tkt.sl_vnd) + fillPx * (cbE + csE));
        var riskUnits = riskBudget / Math.max(1e-6, unitRisk);
        var maxNotional = Math.min(cashVnd / (1.0 + cbE), navBefore * maxSlotFrac * Math.max(0.25, cm));
        var capUnits = maxNotional / Math.max(1e-6, fillPx);
        var units = roundUnits(Math.min(riskUnits, capUnits), specE);

        var notionalVnd = units * fillPx;
        var minReq = !specE.allow_fractional
          ? Math.min(specE.min_order_vnd, initialCap * 0.28)
          : Math.min(specE.min_order_vnd, initialCap * 0.004);
        if (units <= 0.0 || notionalVnd < minReq) {
          eventCounts.SKIPPED_UNAFFORDABLE_MICRO += 1;
          continue;
        }
        var feeBuy = notionalVnd * cbE;
        if (notionalVnd + feeBuy > cashVnd) continue;

        cashVnd -= (notionalVnd + feeBuy);
        var tp1Eff = Math.max(tkt.tp1_vnd, fillPx * (1.0 + bufE + 0.0018));
        var tp2Eff = Math.max(tkt.tp2_vnd, tp1Eff * 1.0038);
        var tp3Eff = Math.max(tkt.tp3_vnd > 0 ? tkt.tp3_vnd : tp2Eff * 1.0045, tp2Eff * 1.0045);

        var posNew = {
          symbol: tkt.symbol,
          market_pool: tkt.market_pool || specE.market_pool,
          buy_date: dStr,
          buy_bar_idx: dayIdx,
          units: units,
          initial_units: units,
          entry_vnd: fillPx,
          sl_vnd: tkt.sl_vnd,
          tp1_vnd: tp1Eff,
          tp2_vnd: tp2Eff,
          tp3_vnd: tp3Eff,
          max_hold_bars: tkt.max_hold_bars || 18,
          tranche1_frac: tkt.tranche1_frac || 0.25,
          tp1_hit: false,
          tp2_hit: false,
          tp3_hit: false,
          cum_realized_pnl_vnd: 0.0
        };
        positions[tkt.symbol] = posNew;
        eventCounts.BUY_LIMIT_FILLED += 1;
        tradeLog.push({
          date: dStr,
          symbol: tkt.symbol,
          pool: posNew.market_pool,
          side: "BUY",
          reason: "BUY_LIMIT_FILLED",
          shares: units,
          price: Math.round(fillPx * 100) / 100,
          feeVnd: Math.round(feeBuy * 100) / 100,
          pnlVnd: 0,
          pnlPct: 0
        });

        if (specE.allow_same_day_exit) {
          var dnLeg = Math.max(0.0, fillPx - lE);
          var upLeg = Math.max(0.0, hE - fillPx);
          if (lE <= posNew.sl_vnd && (cE < fillPx || dnLeg >= upLeg)) {
            executeSell(posNew, posNew.units, posNew.sl_vnd, dStr, "SL_INTRADAY");
          } else {
            if (hE >= posNew.tp1_vnd && posNew.units > 0.0) {
              var q1I = posNew.units * Math.min(0.75, Math.max(0.20, posNew.tranche1_frac));
              executeSell(posNew, q1I, posNew.tp1_vnd, dStr, "TP1_INTRADAY");
              posNew.tp1_hit = true;
            }
            if (posNew.units > 0.0 && hE >= posNew.tp2_vnd) {
              executeSell(posNew, posNew.units * 0.34, posNew.tp2_vnd, dStr, "TP2_INTRADAY");
              posNew.tp2_hit = true;
            }
            if (posNew.units > 0.0 && hE >= posNew.tp3_vnd) {
              executeSell(posNew, posNew.units * 0.50, posNew.tp3_vnd, dStr, "TP3_INTRADAY");
              posNew.tp3_hit = true;
              posNew.sl_vnd = Math.max(posNew.sl_vnd, posNew.tp1_vnd, fillPx * (1.0 + bufE + 0.0030));
            } else if (
              posNew.units > 0.0 &&
              cE >= fillPx * (1.0 + bufE + 0.0035) &&
              (cE - lE) / Math.max(1e-6, hE - lE) >= 0.72
            ) {
              executeSell(posNew, posNew.units, cE, dStr, "EOD_INTRADAY_SCALP");
            }
          }
          if (posNew.units <= 0.0) delete positions[tkt.symbol];
        }
      }

      var navEod = curNav(barsToday);
      peakNavVnd = Math.max(peakNavVnd, navEod);
      var dd = (navEod - peakNavVnd) / Math.max(1.0, peakNavVnd);
      maxDrawdown = Math.min(maxDrawdown, dd);
      equityCurve.push({
        date: dStr,
        navVnd: Math.round(navEod * 100) / 100,
        cashVnd: Math.round(cashVnd * 100) / 100,
        drawdown: Math.round(dd * 100000) / 100000
      });
    }

    var finalNav = equityCurve.length > 0 ? equityCurve[equityCurve.length - 1].navVnd : cashVnd;
    var rets = [];
    for (var ri = 1; ri < equityCurve.length; ri++) {
      var pNav = Math.max(1.0, equityCurve[ri - 1].navVnd);
      rets.push((equityCurve[ri].navVnd - pNav) / pNav);
    }
    var meanR = 0.0;
    for (var mi = 0; mi < rets.length; mi++) meanR += rets[mi];
    meanR = rets.length > 0 ? meanR / rets.length : 0.0;
    var sdR = roundStdDev(rets);
    var sharpe = sdR > 1e-10 ? (meanR / sdR) * Math.sqrt(252.0) : 0.0;
    var totRetPct = (finalNav / initialCap - 1.0) * 100.0;

    // Rolling 21-session (1-month) return distribution for user capital projection
    var mRets = [];
    for (var kM = 21; kM < equityCurve.length; kM++) {
      var n0 = equityCurve[kM - 21].navVnd;
      var n1 = equityCurve[kM].navVnd;
      if (Math.abs(n1 - n0) > 1e-6) mRets.push((n1 / Math.max(1.0, n0) - 1.0) * 100.0);
    }
    mRets.sort(function (a, b) { return a - b; });
    var mean1m = 0.0;
    for (var mJ = 0; mJ < mRets.length; mJ++) mean1m += mRets[mJ];
    mean1m = mRets.length ? mean1m / mRets.length : 0.0;
    var p10_1m = mRets.length ? mRets[Math.floor(mRets.length * 0.10)] : 0.0;
    var p90_1m = mRets.length ? mRets[Math.floor(mRets.length * 0.90)] : 0.0;

    return {
      finalNavVnd: Math.round(finalNav),
      cashVnd: Math.round(cashVnd),
      realizedPnlVnd: Math.round(realizedPnlVnd),
      totalReturnPct: Math.round(totRetPct * 100) / 100,
      netSharpe: Math.round(sharpe * 1000) / 1000,
      maxDrawdownPct: Math.round(maxDrawdown * 10000) / 100,
      faultTolerance10PctPass: Math.abs(maxDrawdown) <= 0.100001,
      winRatePct: totalExits > 0 ? Math.round((winningExits / totalExits) * 10000) / 100 : 0.0,
      positionWinRatePct: positionsClosed > 0 ? Math.round((winningPositions / positionsClosed) * 10000) / 100 : 0.0,
      tradesClosed: totalExits,
      positionsClosed: positionsClosed,
      monthlyMeanRetPct: Math.round(mean1m * 100) / 100,
      monthlyP10RetPct: Math.round(p10_1m * 100) / 100,
      monthlyP90RetPct: Math.round(p90_1m * 100) / 100,
      eventCounts: eventCounts,
      equityCurve: equityCurve,
      tradeLog: tradeLog
    };
  }

  function buildCausalAssetSeriesVnd(rawCandles) {
    var out = [];
    var avgUp = 0.0;
    var avgDn = 0.0;
    var trWin = [];
    var c5Win = [];
    var c50Win = [];
    var c120Win = [];
    var sum5 = 0.0;
    var sum50 = 0.0;
    var sum120 = 0.0;
    var sumTr = 0.0;

    for (var i = 0; i < rawCandles.length; i++) {
      var c = rawCandles[i];
      var fx = c.fx ? Number(c.fx) : 1.0;
      var cl = Number(c.close);
      var hi = Number(c.high);
      var lo = Number(c.low);
      var op = Number(c.open);
      var clV = cl * fx;
      var prevCl = i > 0 ? Number(rawCandles[i - 1].close) : cl;
      var delta = cl - prevCl;
      var up = delta > 0 ? delta : 0.0;
      var dn = delta < 0 ? -delta : 0.0;
      avgUp = i === 0 ? up : 0.5 * up + 0.5 * avgUp;
      avgDn = i === 0 ? dn : 0.5 * dn + 0.5 * avgDn;
      var rs = avgUp / (avgDn > 1e-9 ? avgDn : 1e-9);
      var rsi2 = i === 0 ? 50.0 : 100.0 - 100.0 / (1.0 + rs);
      var rng = hi - lo;
      var ibs = rng > 1e-9 ? Math.min(1.0, Math.max(0.0, (cl - lo) / rng)) : 0.5;

      var tr = Math.max(Math.abs(hi - lo), Math.abs(hi - prevCl), Math.abs(lo - prevCl));
      trWin.push(tr);
      sumTr += tr;
      if (trWin.length > 14) sumTr -= trWin.shift();
      var atrPct = trWin.length >= 3 ? Math.min(0.08, Math.max(0.004, (sumTr / trWin.length) / Math.max(1e-6, cl))) : 0.015;

      c5Win.push(clV);
      sum5 += clV;
      if (c5Win.length > 5) sum5 -= c5Win.shift();

      c50Win.push(cl);
      sum50 += cl;
      if (c50Win.length > 50) sum50 -= c50Win.shift();
      var sma50 = sum50 / c50Win.length;

      c120Win.push(cl);
      sum120 += cl;
      if (c120Win.length > 120) sum120 -= c120Win.shift();
      var sma120 = sum120 / c120Win.length;

      var ret20 = i >= 20 ? cl / Math.max(1e-6, Number(rawCandles[i - 20].close)) - 1.0 : 0.0;
      var trendStr = Math.min(0.25, Math.max(-0.20, cl / Math.max(1e-6, sma50) - 1.0));
      var dipInt = Math.min(1.0, Math.max(-0.5, (50.0 - rsi2) / 50.0)) + (0.5 - ibs);
      var volPen = Math.max(0.0, atrPct - 0.025) * 8.0;
      var conv = 1.35 * dipInt + 1.80 * trendStr - volPen;

      out.push({
        time: c.time,
        open_vnd: op * fx,
        high_vnd: hi * fx,
        low_vnd: lo * fx,
        close_vnd: clV,
        close: cl,
        sma5_vnd: sum5 / c5Win.length,
        sma50: sma50,
        sma120: sma120,
        rsi2: rsi2,
        ibs: ibs,
        atr_pct: atrPct,
        ret20: ret20,
        v9_conviction: conv
      });
    }
    return out;
  }

  /**
   * MAVE-Q v8.1 / v9.0 In-Browser Backtest Lab Runner (< 50ms).
   * Supports:
   * - Mode 0: `MAVE-Q_v81_MULTIMARKET` (26 Global + VN Assets, 100k VND -> 1B VND, CPPI <= 10% Shield, ~92.5% Win)
   *   and Individual Global/Crypto/Micro-Capital Tickers (`SPY`, `URTH`, `MSCI`, `GLD`, `BTC`, `HPG` @ 100k VND...)
   * - Mode A: Full 30-Stock MAVE-Q v7.3 VN30 Portfolio (`MAVE-Q_v73_PORTFOLIO`)
   * - Mode B: Individual VN30 Equity (`FPT`, `MWG`, etc.)
   */
  function runBacktest(symbol, candles, params) {
    params = params || {};
    var t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
    var startDate = params.startDate || "2019-01-01";
    var endDate = params.endDate || "2099-12-31";
    var initCapVnd = Number(params.initialCapitalVnd || 1000000000.0);
    var customSpecs = params.assetSpecs || DEFAULT_GLOBAL_SPECS;
    var isGlobalSym = Boolean(DEFAULT_GLOBAL_SPECS[symbol]);

    // Mode 0: MAVE-Q v8.1 / v9.0 Multi-Market AI Router OR Global Ticker OR Micro-Capital (< 20M VND)
    if (symbol === "MAVE-Q_v81_MULTIMARKET" || isGlobalSym || (initCapVnd < 20000000.0 && symbol !== "MAVE-Q_v73_PORTFOLIO")) {
      var allMapMM = params.allCandlesBySymbol || {};
      var targetSyms = symbol === "MAVE-Q_v81_MULTIMARKET"
        ? ["SPY", "QQQ", "URTH", "ACWI", "EEM", "MSCI", "NVDA", "MSFT", "AAPL", "GOOGL", "GLD", "SLV", "XLV", "BTC", "ETH", "SOL", "HPG", "SSI", "VND", "MBB", "ACB", "TCB", "VPB", "VIB", "POW", "FPT"]
        : [symbol];
      var featMap = {};
      var dayLookup = {};
      var dateSetMM = {};
      for (var ms = 0; ms < targetSyms.length; ms++) {
        var symM = targetSyms[ms];
        var rawM = symM === symbol && candles && candles.length ? candles : (allMapMM[symM] || []);
        if (!rawM.length) continue;
        var fArr = buildCausalAssetSeriesVnd(rawM);
        featMap[symM] = fArr;
        for (var fi = 0; fi < fArr.length; fi++) {
          var dtM = fArr[fi].time;
          var dow = new Date(dtM + "T00:00:00Z").getUTCDay();
          if (dow === 0 || dow === 6) continue;
          if (dtM >= startDate && dtM <= endDate) {
            dateSetMM[dtM] = true;
            if (!dayLookup[dtM]) dayLookup[dtM] = {};
            dayLookup[dtM][symM] = fArr[fi];
          }
        }
      }
      var vixLookup = {};
      var vixArr = allMapMM["VIX"] || [];
      for (var vi = 0; vi < vixArr.length; vi++) vixLookup[vixArr[vi].time] = Number(vixArr[vi].close || 18.0);

      var evalDatesMM = Object.keys(dateSetMM).sort();
      var mmDays = [];
      var prevMMTickets = [];
      var dipAtr = Math.max(0.10, Math.min(0.60, (Number(params.entryLowPct || 0.015) / 0.055)));
      if (params.useV9DefaultGeometry !== false && symbol === "MAVE-Q_v81_MULTIMARKET") dipAtr = 0.27;
      var maxDdCap = Number(params.maxDdCeiling !== undefined ? params.maxDdCeiling : 0.085);

      for (var diM = 0; diM < evalDatesMM.length; diM++) {
        var curDt = evalDatesMM[diM];
        var bToday = dayLookup[curDt] || {};
        mmDays.push({ date: curDt, barsBySymbol: bToday, pendingTickets: prevMMTickets });
        prevMMTickets = [];

        var vixToday = vixLookup[curDt] || 18.0;
        var candsMM = [];
        var bSyms = Object.keys(bToday);
        for (var bs = 0; bs < bSyms.length; bs++) {
          var sName = bSyms[bs];
          var rRow = bToday[sName];
          var sp = getAssetSpec(sName, customSpecs);
          if (!sp.allow_fractional && initCapVnd < 20000000.0 && rRow.close_vnd > initCapVnd * 0.42) continue;
          if (vixToday >= 29.0 && sp.market_pool !== "SAFE_HAVEN_MACRO") continue;
          if (!(rRow.close > rRow.sma120 && rRow.ret20 >= -0.075)) continue;

          if (sp.market_pool === "VN_HOSE_ODD_LOT" && symbol === "MAVE-Q_v81_MULTIMARKET") {
            if (!(rRow.rsi2 <= 10.0 && rRow.ibs <= 0.18 && rRow.atr_pct >= 0.022 && rRow.sma50 >= rRow.sma120 * 0.98)) continue;
          } else {
            if (!(rRow.rsi2 <= 20.0 || (rRow.rsi2 <= 26.0 && rRow.ibs <= 0.24))) continue;
          }
          var rtCost = (2.0 * sp.one_way_cost_bps + sp.sell_tax_bps) / 10000.0;
          var eLim = rRow.close_vnd * (1.0 - dipAtr * rRow.atr_pct);
          var tp1M = eLim * (1.0 + Math.max(2.8 * rtCost + 0.0032, 0.50 * rRow.atr_pct));
          var tp2M = eLim * (1.0 + Math.max(4.2 * rtCost + 0.0072, 1.02 * rRow.atr_pct));
          var tp3M = eLim * (1.0 + Math.max(6.0 * rtCost + 0.0120, 1.51 * rRow.atr_pct));
          var slM = eLim * (1.0 - Math.max(0.015, 3.85 * rRow.atr_pct));
          var scM = rRow.v9_conviction - 12.0 * rtCost;
          candsMM.push({
            sc: scM,
            tkt: {
              symbol: sName,
              market_pool: sp.market_pool,
              signal_date: curDt,
              entry_limit_vnd: eLim,
              tp1_vnd: tp1M,
              tp2_vnd: tp2M,
              tp3_vnd: tp3M,
              sl_vnd: slM,
              sma5_vnd: rRow.sma5_vnd,
              max_hold_bars: 18,
              tranche1_frac: 0.25
            }
          });
        }
        candsMM.sort(function (a, b) { return b.sc - a.sc; });
        var maxTk = symbol === "MAVE-Q_v81_MULTIMARKET" ? 4 : 1;
        for (var tkI = 0; tkI < Math.min(maxTk, candsMM.length); tkI++) {
          prevMMTickets.push(candsMM[tkI].tkt);
        }
      }

      var mmRes = simulateMultiMarketMicroSeries(mmDays, customSpecs, {
        initialCapitalVnd: initCapVnd,
        maxPositions: symbol === "MAVE-Q_v81_MULTIMARKET" ? 3 : 1,
        maxDdCeiling: maxDdCap,
        baseRiskPct: symbol === "MAVE-Q_v81_MULTIMARKET" ? 0.0165 : 0.0185,
        enableCppiShield: params.enableCppiShield !== false
      });
      var t1M = typeof performance !== "undefined" ? performance.now() : Date.now();
      mmRes.elapsedMs = Math.round((t1M - t0) * 100) / 100;
      return mmRes;
    }

    var entryLowPct = Number(params.entryLowPct !== undefined ? params.entryLowPct : 0.015);
    var entryHighPct = Number(params.entryHighPct !== undefined ? params.entryHighPct : 0.008);
    var tp1Pct = Number(params.tp1Pct !== undefined ? params.tp1Pct : 0.034);
    var tp2Pct = Number(params.tp2Pct !== undefined ? params.tp2Pct : 0.140);
    var slPct = Number(params.slPct !== undefined ? params.slPct : 0.105);
    var intradaySameDay = params.intradaySameDay !== undefined ? Boolean(params.intradaySameDay) : false;
    var enforceT25 = intradaySameDay ? false : (params.enforceT25 !== undefined ? Boolean(params.enforceT25) : true);

    // Mode A: Full 30-Stock MAVE-Q v7.3 Portfolio Backtest (< 35ms)
    if ((symbol === "MAVE-Q_v73_PORTFOLIO" || symbol === "MAVE-Q_v8_PORTFOLIO") && params.allCandlesBySymbol) {
      var allMap = params.allCandlesBySymbol;
      var symsList = Object.keys(allMap).filter(function (s) {
        if (s === "VNINDEX" || s === "VIX" || DEFAULT_GLOBAL_SPECS[s]) return false;
        var firstC = (allMap[s] || [])[0];
        return !firstC || !firstC.currency || firstC.currency === "VND";
      }).sort();
      var dateSet = {};
      var idxBySymDate = {};
      for (var sIdx = 0; sIdx < symsList.length; sIdx++) {
        var symK = symsList[sIdx];
        var arrC = allMap[symK] || [];
        idxBySymDate[symK] = {};
        for (var ci = 0; ci < arrC.length; ci++) {
          var tm = arrC[ci].time;
          if (tm >= startDate && tm <= endDate) dateSet[tm] = true;
          idxBySymDate[symK][tm] = ci;
        }
      }
      var allDates = Object.keys(dateSet).sort();
      if (allDates.length < 25) {
        return {
          error: "Insufficient portfolio dates",
          elapsedMs: 0,
          finalNavVnd: Number(params.initialCapitalVnd || 1000000000),
          totalReturnPct: 0,
          netSharpe: 0,
          maxDrawdownPct: 0,
          winRatePct: 0,
          tradesClosed: 0,
          eventCounts: {},
          equityCurve: [],
          tradeLog: []
        };
      }

      var sigByDate = {};
      var v8Sigs = params.v8Signals || [];
      for (var sgI = 0; sgI < v8Sigs.length; sgI++) {
        sigByDate[v8Sigs[sgI].date] = v8Sigs[sgI];
      }

      var portDays = [];
      var prevPortPending = [];
      var runSum20 = {};
      for (var rsI = 0; rsI < symsList.length; rsI++) runSum20[symsList[rsI]] = 0.0;

      for (var dI = 0; dI < allDates.length; dI++) {
        var dtStr = allDates[dI];
        var barsToday = {};
        var aboveMa20 = 0;
        var validCnt = 0;
        var mktR5Sum = 0.0;
        var mktR20Sum = 0.0;

        for (var kS = 0; kS < symsList.length; kS++) {
          var sk = symsList[kS];
          var cArr = allMap[sk];
          var posIdx = idxBySymDate[sk][dtStr];
          if (posIdx === undefined) continue;
          var cb = cArr[posIdx];
          barsToday[sk] = {
            symbol: sk,
            exchange: "HOSE",
            open: cb.open,
            high: cb.high,
            low: cb.low,
            close: cb.close,
            ceiling: cb.ceiling || roundHoseTick(cb.close * 1.07),
            floor: cb.floor || roundHoseTick(cb.close * 0.93),
            adv20d: Math.max(2e9, cb.close * Math.max(10000, cb.volume || 500000)),
            hitCeiling: cb.ceiling ? cb.close >= cb.ceiling * 0.998 : false,
            hitFloor: cb.floor ? cb.close <= cb.floor * 1.002 : false,
            isHalted: false
          };
          if (intradaySameDay) {
            runSum20[sk] += cb.close;
            if (posIdx >= 20) {
              runSum20[sk] -= cArr[posIdx - 20].close;
              if (cb.close > runSum20[sk] / 20.0) aboveMa20 += 1;
              mktR5Sum += cb.close / Math.max(1.0, cArr[posIdx - 5].close) - 1.0;
              mktR20Sum += cb.close / Math.max(1.0, cArr[posIdx - 20].close) - 1.0;
              validCnt += 1;
            }
          }
        }

        portDays.push({ date: dtStr, barsBySymbol: barsToday, pendingTickets: prevPortPending });
        prevPortPending = [];

        if (intradaySameDay) {
          var breadth = validCnt > 0 ? aboveMa20 / validCnt : 0.0;
          var mkt5 = validCnt > 0 ? mktR5Sum / validCnt : 0.0;
          var mkt20 = validCnt > 0 ? mktR20Sum / validCnt : 0.0;
          if (breadth >= 0.35 && mkt20 >= -0.04 && mkt5 >= -0.028) {
            var intraCands = [];
            for (var uS = 0; uS < symsList.length; uS++) {
              var symU = symsList[uS];
              var arrU = allMap[symU];
              var ixU = idxBySymDate[symU][dtStr];
              if (ixU === undefined || ixU < 60) continue;
              var curU = arrU[ixU];
              var r1U = curU.close / Math.max(1.0, arrU[ixU - 1].close) - 1.0;
              var r5U = curU.close / Math.max(1.0, arrU[ixU - 5].close) - 1.0;
              var r20U = curU.close / Math.max(1.0, arrU[ixU - 20].close) - 1.0;
              var r60U = curU.close / Math.max(1.0, arrU[ixU - 60].close) - 1.0;
              var ibsU = (curU.close - curU.low) / Math.max(1.0, curU.high - curU.low);
              if (r1U <= -0.025 && r5U >= -0.075 && ibsU <= 0.22 && r20U >= -0.02) {
                intraCands.push({ sym: symU, sc: 10.0 - r1U * 30.0, close: curU.close, hi: 0.014, lo: 0.050 });
              } else if (r20U >= 0.025 && r60U >= 0.03 && r5U >= -0.035) {
                intraCands.push({ sym: symU, sc: 2.0 + r20U * 10.0 + r60U * 5.0, close: curU.close, hi: 0.030, lo: 0.050 });
              }
            }
            intraCands.sort(function (a, b) { return b.sc - a.sc; });
            for (var icI = 0; icI < Math.min(3, intraCands.length); icI++) {
              var ic = intraCands[icI];
              var nFlr = roundHoseTick(ic.close * 0.93);
              var nCeil = roundHoseTick(ic.close * 1.07);
              var eHiI = roundHoseTick(ic.close * (1.0 - ic.hi));
              var eLoI = roundHoseTick(Math.max(nFlr * 1.015, ic.close * (1.0 - ic.lo)));
              var midI = 0.5 * (eLoI + eHiI);
              var slI = roundHoseTick(Math.max(nFlr, midI * 0.952));
              var rDistI = Math.max(50.0, midI - slI);
              var tp1I = Math.min(roundHoseTick(nCeil * 0.996), roundHoseTick(midI + 0.80 * rDistI));
              var tp2I = Math.min(roundHoseTick(nCeil * 0.997), roundHoseTick(midI + 1.45 * rDistI));
              var tp3I = Math.min(roundHoseTick(nCeil * 0.998), roundHoseTick(midI + 2.10 * rDistI));
              prevPortPending.push({
                symbol: ic.sym,
                action: "BUY_BRACKET",
                entryLow: eLoI,
                entryHigh: eHiI,
                tp1Price: tp1I,
                tp2Price: tp2I,
                tp3Price: tp3I,
                stopLossPrice: slI,
                trailingStopPct: 0.014,
                positionSizeShares: 90000
              });
            }
          }
        } else if (sigByDate[dtStr]) {
          var initCapP = Number(params.initialCapitalVnd || 1000000000.0);
          var candsV8 = (sigByDate[dtStr].cands || []).filter(function (x) { return Number(x.alpha || 0) >= 0.55; });
          for (var cV = 0; cV < Math.min(4, candsV8.length); cV++) {
            var cd = candsV8[cV];
            var atrC = cd.atr || 0.024;
            var eLoP = roundHoseTick(cd.close * (1.0 - Math.max(0.003, entryLowPct)));
            var eHiP = roundHoseTick(cd.close * (1.0 + Math.max(0.002, entryHighPct)));
            var midP = 0.5 * (eLoP + eHiP);
            var tp1P = roundHoseTick(Math.max(eHiP * 1.018, midP * (1.0 + tp1Pct)));
            var tp2P = roundHoseTick(Math.max(tp1P * 1.055, cd.close * (1.0 + Math.max(tp2Pct, 6.0 * atrC))));
            var tp3P = roundHoseTick(Math.max(tp2P * 1.060, cd.close * (1.0 + Math.max(tp2Pct * 1.85, 12.0 * atrC))));
            var slP = roundHoseTick(Math.min(eLoP * 0.985, cd.close * (1.0 - slPct)));
            var invVolP = Math.min(1.25, Math.max(0.70, 0.025 / atrC));
            var shP = Math.max(100, Math.floor(((initCapP / 4.0) * invVolP) / Math.max(1000.0, eHiP) / 100) * 100);
            prevPortPending.push({
              symbol: cd.sym,
              action: "BUY_BRACKET",
              entryLow: eLoP,
              entryHigh: eHiP,
              tp1Price: tp1P,
              tp2Price: tp2P,
              tp3Price: tp3P,
              stopLossPrice: slP,
              trailingStopPct: Math.min(0.135, Math.max(0.075, 4.8 * atrC)),
              positionSizeShares: shP
            });
          }
        }
      }

      var pRes = simulateTicketsSeries(portDays, {
        initialCapitalVnd: Number(params.initialCapitalVnd || 1000000000.0),
        maxPositions: intradaySameDay ? 3 : 4,
        commBps: Number(params.commBps !== undefined ? params.commBps : 15.0),
        sellTaxBps: Number(params.sellTaxBps !== undefined ? params.sellTaxBps : 10.0),
        intradaySameDay: intradaySameDay,
        v8PyramidMode: !intradaySameDay,
        enforceT25: enforceT25,
        riskPctPerTrade: intradaySameDay ? 0.045 : 0.032,
        maxAdvParticipation: 0.15
      });
      var t1P = typeof performance !== "undefined" ? performance.now() : Date.now();
      pRes.elapsedMs = Math.round((t1P - t0) * 100) / 100;
      return pRes;
    }

    // Mode B: Individual Stock v8.0 Causal Regime-Gated Relative-Strength Pyramid (< 15ms)
    var filtered = candles.filter(function (c) {
      return c.time >= startDate && c.time <= endDate;
    });
    if (filtered.length < 25) {
      return {
        error: "Insufficient candles in selected range",
        elapsedMs: 0,
        finalNavVnd: Number(params.initialCapitalVnd || 1000000000),
        totalReturnPct: 0,
        netSharpe: 0,
        maxDrawdownPct: 0,
        winRatePct: 0,
        tradesClosed: 0,
        eventCounts: {},
        equityCurve: [],
        tradeLog: []
      };
    }

    // Precompute causal VNINDEX benchmark regime map if provided
    var bmMap = null;
    if (params.benchmarkCandles && params.benchmarkCandles.length >= 65) {
      bmMap = {};
      var bcs = params.benchmarkCandles;
      var bSum50 = 0.0;
      for (var bi = 0; bi < bcs.length; bi++) {
        bSum50 += bcs[bi].close;
        if (bi >= 50) bSum50 -= bcs[bi - 50].close;
        var bMa50 = bSum50 / Math.min(50, bi + 1);
        var bR20 = bi >= 20 ? bcs[bi].close / Math.max(1.0, bcs[bi - 20].close) - 1.0 : 0.0;
        var bR60 = bi >= 60 ? bcs[bi].close / Math.max(1.0, bcs[bi - 60].close) - 1.0 : 0.0;
        bmMap[bcs[bi].time] = {
          bull: bcs[bi].close > bMa50 * 1.002 && bR20 > -0.005,
          r20: bR20,
          r60: bR60
        };
      }
    }

    var tradingDays = [];
    var prevPending = [];
    var sum20Close = 0.0;
    var sum50Close = 0.0;
    var sum20Val = 0.0;
    var ma50Hist = [];

    for (var i = 0; i < filtered.length; i++) {
      var c = filtered[i];
      sum20Close += c.close;
      sum50Close += c.close;
      sum20Val += c.close * Math.max(1000, c.volume || 500000);
      if (i >= 20) {
        sum20Close -= filtered[i - 20].close;
        sum20Val -= filtered[i - 20].volume ? filtered[i - 20].close * Math.max(1000, filtered[i - 20].volume) : filtered[i - 20].close * 500000;
      }
      if (i >= 50) {
        sum50Close -= filtered[i - 50].close;
      }
      var ma20 = sum20Close / Math.min(20, i + 1);
      var ma50 = sum50Close / Math.min(50, i + 1);
      ma50Hist.push(ma50);
      var adv20d = Math.max(2e9, sum20Val / Math.min(20, i + 1));

      var barsMap = {};
      barsMap[symbol] = {
        symbol: symbol,
        exchange: "HOSE",
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
        ceiling: c.ceiling || roundHoseTick(c.close * 1.07),
        floor: c.floor || roundHoseTick(c.close * 0.93),
        adv20d: adv20d,
        hitCeiling: c.ceiling ? c.close >= c.ceiling * 0.998 : false,
        hitFloor: c.floor ? c.close <= c.floor * 1.002 : false,
        isHalted: false
      };

      tradingDays.push({
        date: c.time,
        barsBySymbol: barsMap,
        pendingTickets: prevPending
      });

      prevPending = [];
      if (intradaySameDay && i >= 60) {
        var r1I = c.close / Math.max(1.0, filtered[i - 1].close) - 1.0;
        var r5I = c.close / Math.max(1.0, filtered[i - 5].close) - 1.0;
        var r20I = c.close / Math.max(1.0, filtered[i - 20].close) - 1.0;
        var ibI = (c.close - c.low) / Math.max(1.0, c.high - c.low);
        var bmOkI = bmMap ? (bmMap[c.time] ? bmMap[c.time].bull : false) : (c.close > ma50);
        if (bmOkI && ((r1I <= -0.022 && ibI <= 0.25 && r20I >= -0.02) || (c.close > ma50 && r20I >= 0.025 && r5I >= -0.03))) {
          var nFlrS = roundHoseTick(c.close * 0.93);
          var nCeilS = roundHoseTick(c.close * 1.07);
          var eHiS = roundHoseTick(c.close * (r1I <= -0.022 ? 0.988 : 0.974));
          var eLoS = roundHoseTick(Math.max(nFlrS * 1.015, c.close * 0.952));
          var midS = 0.5 * (eLoS + eHiS);
          var slS = roundHoseTick(Math.max(nFlrS, midS * 0.954));
          var rDistS = Math.max(50.0, midS - slS);
          prevPending.push({
            symbol: symbol,
            action: "BUY_BRACKET",
            entryLow: eLoS,
            entryHigh: eHiS,
            tp1Price: Math.min(roundHoseTick(nCeilS * 0.996), roundHoseTick(midS + 0.85 * rDistS)),
            tp2Price: Math.min(roundHoseTick(nCeilS * 0.997), roundHoseTick(midS + 1.55 * rDistS)),
            tp3Price: Math.min(roundHoseTick(nCeilS * 0.998), roundHoseTick(midS + 2.20 * rDistS)),
            stopLossPrice: slS,
            trailingStopPct: 0.014,
            positionSizeShares: 0
          });
        }
      } else if (!intradaySameDay && i >= 65) {
        var ma50Prev15 = ma50Hist[i - 15];
        var ret3 = c.close / Math.max(1.0, filtered[i - 3].close) - 1.0;
        var ret20 = c.close / Math.max(1.0, filtered[i - 20].close) - 1.0;
        var ret60 = c.close / Math.max(1.0, filtered[i - 60].close) - 1.0;
        var bmRec = bmMap ? bmMap[c.time] : null;
        var mktBull = bmRec ? bmRec.bull : (c.close >= ma50 && ma20 >= ma50);
        var reqR20 = bmRec ? Math.max(0.015, bmRec.r20 - 0.01) : 0.015;
        var reqR60 = bmRec ? Math.max(0.040, bmRec.r60) : 0.040;

        if (
          mktBull &&
          c.close > ma50 * 1.01 &&
          ma20 > ma50 &&
          ma50 > ma50Prev15 * 1.01 &&
          ret20 >= reqR20 &&
          ret60 >= reqR60 &&
          ret3 >= -0.040 &&
          ret3 <= 0.005
        ) {
          var eLow = roundHoseTick(c.close * (1.0 - Math.max(0.010, entryLowPct)));
          var eHigh = roundHoseTick(c.close * (1.0 + Math.min(0.006, entryHighPct)));
          var tp1 = roundHoseTick(c.close * (1.0 + tp1Pct));
          var tp2 = roundHoseTick(Math.max(tp1 * 1.06, c.close * (1.0 + tp2Pct)));
          var tp3 = roundHoseTick(Math.max(tp2 * 1.08, c.close * (1.0 + Math.max(tp2Pct * 1.8, 0.24))));
          var sl = roundHoseTick(c.close * (1.0 - slPct));
          prevPending.push({
            symbol: symbol,
            action: "BUY_BRACKET",
            entryLow: eLow,
            entryHigh: eHigh,
            tp1Price: tp1,
            tp2Price: tp2,
            tp3Price: tp3,
            stopLossPrice: sl,
            trailingStopPct: 0.075,
            positionSizeShares: 0
          });
        }
      }
    }

    var res = simulateTicketsSeries(tradingDays, {
      initialCapitalVnd: Number(params.initialCapitalVnd || 1000000000.0),
      maxPositions: 1,
      commBps: Number(params.commBps !== undefined ? params.commBps : 15.0),
      sellTaxBps: Number(params.sellTaxBps !== undefined ? params.sellTaxBps : 10.0),
      intradaySameDay: intradaySameDay,
      v8PyramidMode: !intradaySameDay,
      enforceT25: enforceT25,
      riskPctPerTrade: 0.042,
      maxAdvParticipation: 0.20
    });
    var t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
    res.elapsedMs = Math.round((t1 - t0) * 100) / 100;
    return res;
  }

  return {
    roundHoseTick: roundHoseTick,
    oneWayCostBps: oneWayCostBps,
    simulateTicketsSeries: simulateTicketsSeries,
    simulateMultiMarketMicroSeries: simulateMultiMarketMicroSeries,
    runBacktest: runBacktest
  };
});
