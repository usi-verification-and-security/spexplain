#!/bin/awk -f

function assert(condition, string) {
    if (!condition) {
        printf("%s:%d: assertion failed: %s\n", FILENAME, FNR, string) > "/dev/stderr"
        _assert_exit = 1
        exit 1
    }
}

/Dataset size:/ {
   assert(dataset_size == "", "Multiple occurencies of dataset size!")
   dataset_size = $NF
}

## spexplain writes 'Limited number of samples: <N>'
/[Nn]umber of samples:/ {
   assert(max_samples == "", "Multiple occurencies of max no. samples!")
   max_samples = $NF
   assert(max_samples < dataset_size, "max_samples < dataset_size : " max_samples " < " dataset_size)
}

/Number of variables:/ {
   assert(variables_cnt == "", "Multiple occurencies of no. variables!")
   variables_cnt = $NF
}

/Timeout per sample/ {
   assert(timeout_per == "", "Multiple occurencies of timeout per sample!")
   timeout_per = $NF
}

/expected output:/ {
   expected = $NF
}

/computed output:/ {
   computed = $NF
   assert(expected != "" && computed != "")
   total_cnt++
   if (computed == expected) correct_cnt++
}

/#features:/ {
   split($NF, nums, "/")
   sum_size += nums[1]
   div_sum_size += nums[2]
}

/#fixed features:/ {
   split($NF, nums, "/")
   sum_fixed += nums[1]
   div_sum_fixed += nums[2]
   cnt_fixed++
}

/#terms:/ {
   sum_termsize += $NF
   cnt_termsize++
}

/#checks:/ {
   sum_checks += $NF
   cnt_checks++
}

/<timeout>/ {
   timeouts_cnt++
}

## Input explanations (-E) that are not explanations
/<invalid>/ {
   invalid_cnt++
}

/relVolume\*:/ {
   split($NF, nums, "%")
   sum_volume += nums[1]
   cnt_volume++
}

END {
   if (_assert_exit)
      exit 1

   if (total_cnt > 0) {
      print("Total: " total_cnt)
      expected_cnt = (max_samples == "") ? dataset_size : max_samples
      # allow_partial (set via -v): accept runs that processed only the first samples
      if (allow_partial && total_cnt < expected_cnt) {
         print("Partial of: " expected_cnt)
      } else if (max_samples == "") {
         assert(total_cnt == dataset_size, "total_cnt == dataset_size: " total_cnt " == " dataset_size " (set ALLOW_PARTIAL=1 to accept partial runs)")
      } else {
         assert(total_cnt == max_samples, "total_cnt == max_samples: " total_cnt " == " max_samples " (set ALLOW_PARTIAL=1 to accept partial runs)")
      }

      if (cnt_checks > 0) {
         assert(total_cnt == 0 || total_cnt == cnt_checks, "total_cnt == cnt_checks: " total_cnt " == " cnt_checks)
      }

      if (timeouts_cnt == "") timeouts_cnt = 0
      if (invalid_cnt == "") invalid_cnt = 0
      completed_cnt = total_cnt - timeouts_cnt - invalid_cnt
   }
   if (variables_cnt > 0) {
      print("Features: " variables_cnt)
   }
   if (timeout_per != "") print("Timeout per sample [s]: " timeout_per)
   if (total_cnt > 0) {
      print("Timeouts: " timeouts_cnt)
      # printf("avg #timeouts: %.1f%%\n", (timeouts_cnt/total_cnt)*100)
      printf("avg #completed: %.1f%%\n", (completed_cnt/total_cnt)*100)
      printf("avg #invalid input explanations: %.1f%%\n", (invalid_cnt/total_cnt)*100)
      printf("avg #correct classifications (incl. timeouted): %.1f%%\n", (correct_cnt/total_cnt)*100)
   }
   if (div_sum_size > 0) {
      printf("avg #any features: %.1f%%\n", (sum_size/div_sum_size)*100)
      ## Unknown in the explanations that are not intervals (and not printed by older engines for the abductive ones)
      if (cnt_fixed > 0 && cnt_fixed == completed_cnt) printf("avg #fixed features: %.1f%%\n", (sum_fixed/div_sum_fixed)*100)
   }
   ## Older engines do not print '#terms' of abductive explanations: no average from the others only
   if (cnt_termsize > 0 && cnt_termsize == completed_cnt) {
      printf("avg #terms: %.1f\n", (sum_termsize/cnt_termsize))
   }
   ## Unknown in the explanations that are not intervals (and not printed by older engines for the abductive ones)
   if (cnt_volume > 0 && cnt_volume == completed_cnt) {
      printf("avg relVolume*: %.2f%%\n", sum_volume/cnt_volume)
   }
   if (cnt_checks > 0) {
      printf("avg #checks: %.1f\n", (sum_checks/cnt_checks))
   }
}
