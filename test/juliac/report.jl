"""
    report(label, values)

Write a named block of numerical coefficients in column-major order to stdout.
"""
function report(label, values)
    println(Core.stdout, label)
    for value in values
        println(Core.stdout, value)
    end
end
